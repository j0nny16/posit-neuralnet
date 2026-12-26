#ifndef ROUNDED_MATRIX_HPP
#define ROUNDED_MATRIX_HPP

// Matrix products of floats, and the convolutions made of them. Every sum is taken in float32 and in the same order
// whatever the number of threads is

// General headers
#include <algorithm>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <vector>

// Custom headers
#include "../utils/parallel.hpp"

namespace rounded {

// Two registers of 8 numbers side by side
constexpr size_t panel = 16;
typedef float Lanes __attribute__((vector_size(32), aligned(4), may_alias));

// c[rows][16] += a[rows][depth] * b[depth][16]
template <size_t rows>
void product_kernel(size_t const depth, float const* a, size_t const lda, float const* b, float* c, size_t const ldc) {
	Lanes left[rows], right[rows];
	for(size_t r=0; r<rows; r++) {
		left[r] = *reinterpret_cast<Lanes const*>(c + r*ldc);
		right[r] = *reinterpret_cast<Lanes const*>(c + r*ldc + 8);
	}
	for(size_t k=0; k<depth; k++) {
		Lanes const l = *reinterpret_cast<Lanes const*>(b + k*panel), h = *reinterpret_cast<Lanes const*>(b + k*panel + 8);
		#pragma GCC unroll 6
		for(size_t r=0; r<rows; r++) {
			float const x = a[r*lda+k];
			left[r] += x*l;
			right[r] += x*h;
		}
	}
	for(size_t r=0; r<rows; r++) {
		*reinterpret_cast<Lanes*>(c + r*ldc) = left[r];
		*reinterpret_cast<Lanes*>(c + r*ldc + 8) = right[r];
	}
}

// c[n][m] += a[n][depth] * b[depth][m] on the calling thread
inline void multiply_add_serial(size_t const n, size_t const depth, size_t const m, float const* a, size_t const lda,
		float const* b, size_t const ldb, float* c, size_t const ldc) {
	size_t constexpr rows = 6, part = 256;
	thread_local std::vector<float> packed;
	packed.resize(part*panel);
	for(size_t k=0; k<depth; k+=part) {
		size_t const d = std::min(part, depth-k);
		for(size_t j=0; j<m; j+=panel) {
			size_t const w = std::min(panel, m-j);
			for(size_t l=0; l<d; l++) {
				float* const line = packed.data() + l*panel;
				std::copy_n(b + (k+l)*ldb + j, w, line);
				std::fill(line+w, line+panel, 0.0f);
			}
			for(size_t i=0; i<n; i+=rows) {
				size_t const r = std::min(rows, n-i);
				float edge[rows*panel];
				float* to = c + i*ldc + j;
				size_t stride = ldc;
				if(w<panel) {
					std::fill(edge, edge+rows*panel, 0.0f);
					for(size_t q=0; q<r; q++)
						std::copy_n(to + q*ldc, w, edge + q*panel);
					to = edge;
					stride = panel;
				}
				float const* const from = a + i*lda + k;
				switch(r) {
				case 1: product_kernel<1>(d, from, lda, packed.data(), to, stride); break;
				case 2: product_kernel<2>(d, from, lda, packed.data(), to, stride); break;
				case 3: product_kernel<3>(d, from, lda, packed.data(), to, stride); break;
				case 4: product_kernel<4>(d, from, lda, packed.data(), to, stride); break;
				case 5: product_kernel<5>(d, from, lda, packed.data(), to, stride); break;
				default: product_kernel<6>(d, from, lda, packed.data(), to, stride);
				}
				if(w<panel)
					for(size_t q=0; q<r; q++)
						std::copy_n(edge + q*panel, w, c + (i+q)*ldc + j);
			}
		}
	}
}

// The same on all threads
inline void multiply_add(size_t const n, size_t const depth, size_t const m, float const* a, float const* b, float* c) {
	size_t const smallest = std::max<size_t>(16, 200000 / std::max<size_t>(1, depth*m));
	parallel_blocks(n, smallest, 6, [&](size_t const begin, size_t const end) {
		multiply_add_serial(end-begin, depth, m, a + begin*depth, depth, b, m, c + begin*m, m);
	});
}

// b[m][n] = a[n][m]
inline void transpose(size_t const n, size_t const m, float const* a, float* b) {
	size_t constexpr part = 16;
	parallel_blocks(m, std::max<size_t>(part, 65536/std::max<size_t>(1, n)), part, [&](size_t const begin, size_t const end) {
		for(size_t i=0; i<n; i+=part)
			for(size_t j=begin; j<end; j+=part)
				for(size_t p=i; p<std::min(n, i+part); p++)
					for(size_t q=j; q<std::min(end, j+part); q++)
						b[q*n+p] = a[p*m+q];
	});
}

// A convolution leads from a large image to a small one, and a transposed convolution back. The weight is
// [channels of the small image][channels of the large one][kernel][kernel] for both
struct Geometry {
	size_t batch, large, small;				// images, and channels
	size_t height, width;					// of the large image
	size_t kernel, stride, padding;

	size_t rows() const { return (height + 2*padding - kernel) / stride + 1; }		// of the small image
	size_t columns() const { return (width + 2*padding - kernel) / stride + 1; }
	size_t places() const { return rows()*columns(); }
	size_t patch() const { return large*kernel*kernel; }

	// Calls f(number in the patches, number in the image) for all pixels of one image that lie inside. patches: [places][patch]
	template <typename Function>
	void each(Function&& f) const {
		size_t const h = rows(), w = columns();
		for(size_t y=0; y<h; y++) for(size_t x=0; x<w; x++) for(size_t c=0; c<large; c++) for(size_t i=0; i<kernel; i++) {
			size_t const row = y*stride + i;
			if(row<padding || row>=height+padding)
				continue;
			for(size_t j=0; j<kernel; j++) {
				size_t const column = x*stride + j;
				if(column>=padding && column<width+padding)
					f(((y*w+x)*large + c)*kernel*kernel + i*kernel + j, (c*height + row-padding)*width + column-padding);
			}
		}
	}
};

// small[batch][small][rows][columns] = convolution of large. turned: the weight as [patch][small]
inline void to_small(Geometry const& g, float const* large, float const* turned, float* small) {
	size_t const places = g.places(), patch = g.patch(), image = g.large*g.height*g.width;
	parallel_for(g.batch, [&](size_t const b) {
		thread_local std::vector<float> patches, sums;
		patches.assign(places*patch, 0);
		sums.assign(places*g.small, 0);
		float const* const from = large + b*image;
		g.each([&](size_t const p, size_t const i) { patches[p] = from[i]; });
		multiply_add_serial(places, patch, g.small, patches.data(), patch, turned, g.small, sums.data(), g.small);
		float* const to = small + b*g.small*places;
		for(size_t l=0; l<places; l++)
			for(size_t s=0; s<g.small; s++)
				to[s*places+l] = sums[l*g.small+s];
	});
}

// large = transposed convolution of small: the gradient of to_small with respect to large. weight: [small][patch]
inline void to_large(Geometry const& g, float const* small, float const* weight, float* large) {
	size_t const places = g.places(), patch = g.patch(), image = g.large*g.height*g.width;
	parallel_for(g.batch, [&](size_t const b) {
		thread_local std::vector<float> patches, turned;
		patches.assign(places*patch, 0);
		turned.resize(places*g.small);
		float const* const from = small + b*g.small*places;
		for(size_t s=0; s<g.small; s++)
			for(size_t l=0; l<places; l++)
				turned[l*g.small+s] = from[s*places+l];
		multiply_add_serial(places, g.small, patch, turned.data(), g.small, weight, patch, patches.data(), patch);
		float* const to = large + b*image;
		std::fill(to, to+image, 0.0f);
		g.each([&](size_t const p, size_t const i) { to[i] += patches[p]; });
	});
}

// weight[small][patch] = the sum over all images and places of small times large: the gradient of both with respect to the weight
inline void to_weight(Geometry const& g, float const* small, float const* large, float* weight) {
	size_t const places = g.places(), patch = g.patch(), image = g.large*g.height*g.width, size = g.small*patch;
	size_t constexpr part = 8;				// images that share a sum. Fixed, so that threads do not matter
	size_t const parts = (g.batch+part-1) / part;
	std::vector<float> sums(parts*size);
	parallel_for(parts, [&](size_t const p) {
		thread_local std::vector<float> patches;
		for(size_t b=p*part; b<std::min(g.batch, (p+1)*part); b++) {
			patches.assign(places*patch, 0);
			float const* const from = large + b*image;
			g.each([&](size_t const q, size_t const i) { patches[q] = from[i]; });
			multiply_add_serial(g.small, places, patch, small + b*g.small*places, places, patches.data(), patch, sums.data() + p*size, patch);
		}
	});
	std::copy_n(sums.data(), size, weight);
	for(size_t p=1; p<parts; p++)
		for(size_t i=0; i<size; i++)
			weight[i] += sums[p*size+i];
}

} // namespace rounded

#endif /* ROUNDED_MATRIX_HPP */
