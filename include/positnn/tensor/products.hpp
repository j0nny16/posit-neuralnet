#ifndef PRODUCTS_HPP
#define PRODUCTS_HPP

// Matrix products, convolutions and their gradients with the vector code of the posit library
// (universal/number/posit/batch.hpp) and LL_THREADS threads.
//
// Every output is the exact sum of its products rounded once: what the loops with quires in matrix.hpp,
// convolution.hpp and transposed_convolution.hpp compute, bit for bit. There are two versions: `vectors` for posits of
// 8, 16 and 32 bits on processors with AVX2, and `scalar` for the others. The program asks the processor when it runs.
// The loops remain for posits that have neither, for QUIRE_MODE=0, which rounds every product, and for POSITNN_VECTORIZED=0.

// General headers
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <vector>
#include <universal/number/posit/posit.hpp>

// Custom headers
#include "../utils/arrays.hpp"
#include "../utils/parallel.hpp"
#include "../utils/Quire.hpp"

namespace vectorized {

// Shape of a convolution with input[batch, in_channels, in_h, in_w], output[batch, out_channels, out_h, out_w]
// and weight[out_channels, in_channels, kernel_h, kernel_w]
struct Convolution {
	size_t batch;
	size_t in_channels, in_h, in_w;
	size_t out_channels, out_h, out_w;
	size_t kernel_h, kernel_w;
	size_t stride, padding, dilation;
};

#if POSITNN_VECTORIZED && defined(QUIRE_MODE) && QUIRE_MODE!=0

namespace batch = sw::universal::posit_batch;

using Offsets = std::vector<ptrdiff_t>;

// 0, step, 2*step, ...
inline Offsets offsets(size_t const n, size_t const step) {
	Offsets o(n);
	for(size_t i=0; i<n; i++)
		o[i] = static_cast<ptrdiff_t>(i*step);
	return o;
}

#if POSIT_BATCH_AVX2

// With AVX2
namespace vectors {

using batch::extent;

// Outputs that are worth a task of their own, some 20 us, if each has this many terms
inline size_t worth_a_task(size_t const terms) {
	return 1 + static_cast<size_t>(20000 / (1 + 0.04*static_cast<double>(terms)));
}

// Memory for n numbers that the thread keeps from one layer to the next. Valid until its next call
template <typename Real>
Real* workspace(size_t const n) {
	static thread_local std::unique_ptr<batch::buffer<Real>> memory;
	static thread_local size_t size = 0;
	if(size < n) {
		memory.reset();
		memory.reset(new batch::buffer<Real>(n));
		size = n;
	}
	return memory->data();
}

// The range of n posits
template <unsigned nbits, unsigned es>
extent range_of(posit<nbits, es> const* x, size_t const n) {
	size_t constexpr block = 1<<19;
	if(n <= block)
		return batch::extent_of(x, n);

	std::vector<extent> parts((n+block-1) / block);
	parallel_for(parts.size(), [&](size_t const i){
		parts[i] = batch::extent_of(x + i*block, std::min(block, n - i*block));
	});
	extent all;
	for(extent const& part : parts)
		all = batch::join(all, part);
	return all;
}

// How many of n posits are not zero
template <unsigned nbits, unsigned es>
size_t nonzeros_of(posit<nbits, es> const* x, size_t const n) {
	size_t constexpr block = 1<<19;
	if(n <= block)
		return batch::count_nonzeros(x, n);

	std::vector<size_t> parts((n+block-1) / block);
	parallel_for(parts.size(), [&](size_t const i){
		parts[i] = batch::count_nonzeros(x + i*block, std::min(block, n - i*block));
	});
	return std::accumulate(parts.begin(), parts.end(), size_t(0));
}

// Calls function(Real()) with the shortest native type that is good for sums of so many products: float if the
// ranges show that it holds all sums exactly, which takes a posit with 8 bits and small exponents
template <unsigned nbits, typename Function>
void with_native_type(extent const& a, extent const& b, size_t const terms, extent const& c, Function&& function) {
	if constexpr(nbits == 8) {
		if(batch::exact<float>(a, b, terms, c)) {
			function(float());
			return;
		}
	}
	function(double());
}

// A matrix product: c(i,j) = addend(j) + sum of a(i,k)*b(j,k) over k<terms.
// a(i,k) = a[a_row[i] + a_column[k]] of a_size posits, b(j,k) likewise, and c(i,j) = c[i*c_row + j]
template <unsigned nbits, unsigned es>
void matmul(size_t const rows, size_t const columns, size_t const terms,
			posit<nbits, es> const* a, size_t const a_size, Offsets const& a_row, Offsets const& a_column,
			posit<nbits, es> const* b, size_t const b_size, Offsets const& b_row, Offsets const& b_column,
			posit<nbits, es> const* addend, posit<nbits, es>* c, size_t const c_row	) {

	using Posit = posit<nbits, es>;

	extent const range_a = range_of(a, a_size), range_b = range_of(b, b_size);
	extent const range_c = (addend != nullptr) ? range_of(addend, columns) : extent();
	Offsets const out_row = offsets(rows, c_row);
	batch::operand<Posit> const B{b, b_row.data(), b_column.data()};

	with_native_type<nbits>(range_a, range_b, terms, range_c, [&](auto const real){
		using Real = std::remove_const_t<decltype(real)>;
		using Products = batch::products<nbits, es, uint8_t, Real>;

		Real* const x = workspace<Real>(a_size);
		parallel_blocks(a_size, 2*arrays::block, 64, [&](size_t const begin, size_t const end){
			batch::decode(a+begin, end-begin, x+begin);
		});
		batch::operand<Real> const A{x, a_row.data(), a_column.data()};

		// Threads share the output by its columns, and each prepares its own part of b, or by its rows. No two of
		// them write to the same cache line all the time
		size_t constexpr line = std::max<size_t>(64/sizeof(Posit), Products::width);
		size_t const outputs = worth_a_task(terms);

		if(rows<=256 && (columns>=2*line*parallel_threads() || rows*columns<2*outputs || parallel_threads()==1)) {
			parallel_blocks(columns, outputs/rows + 1, line, [&](size_t const begin, size_t const end){
				batch::multiply(A, range_a, rows, {b, b_row.data()+begin, b_column.data()}, range_b, end-begin, terms,
								(addend!=nullptr) ? addend+begin : nullptr, batch::destination<Posit>{c+begin, out_row.data(), 1});
			});
		}
		else {
			Products const p(B, range_b, columns, terms, addend);
			parallel_blocks(rows, outputs/columns + 1, batch::kernel_rows, [&](size_t const begin, size_t const end){
				p.run(A, range_a, begin, end, {c, out_row.data(), 1});
			});
		}
	});
}

// The same for a[i*a_row + k*a_column] and b[j*b_row + k*b_column], all without gaps
template <unsigned nbits, unsigned es>
void matmul(size_t const rows, size_t const columns, size_t const terms,
			posit<nbits, es> const* a, size_t const a_row, size_t const a_column,
			posit<nbits, es> const* b, size_t const b_row, size_t const b_column,
			posit<nbits, es> const* addend, posit<nbits, es>* c	) {
	matmul(	rows, columns, terms,
			a, rows*terms, offsets(rows, a_row), offsets(terms, a_column),
			b, columns*terms, offsets(columns, b_row), offsets(terms, b_column), addend, c, columns	);
}

// Images in memory with a border of zeros, wide enough for every position of a kernel
struct Canvas {
	size_t height, width;		// of the image
	size_t top, left;			// border before the image
	size_t row, image;			// distance from one row, and from one image to the next

	Canvas(	size_t const _height, size_t const _width, size_t const _top, size_t const _left,
			size_t const bottom, size_t const right	) :
		height(_height), width(_width), top(_top), left(_left),
		row(_left+_width+right), image((_top+_height+bottom)*row)
	{ }

	// Numbers that n images take, and those behind the last one that vector code may read
	size_t size(size_t const n) const { return n*image + 8; }

	template <typename Real>
	void clear(Real* y, size_t const n) const {
		std::fill(y, y+size(n), Real(0));
	}

	// Values of n images. The border of y is zero already
	template <typename Real, unsigned nbits, unsigned es>
	void decode(posit<nbits, es> const* x, size_t const n, Real* y) const {
		if(image == height*width) {
			batch::decode(x, n*image, y);
			return;
		}
		for(size_t i=0; i<n; i++)
			for(size_t h=0; h<height; h++)
				batch::decode(x + (i*height + h)*width, width, y + i*image + (top+h)*row + left);
	}
};

// Border behind the input along one axis, for the last position of the kernel at the last output pixel
inline size_t border_after(Convolution const& C, size_t const in_size, size_t const out_size, size_t const kernel_size) {
	size_t const needed = (out_size-1)*C.stride + (kernel_size-1)*C.dilation + 1;
	return (needed>C.padding+in_size) ? needed-C.padding-in_size : 0;
}

// Samples whose outputs make at least two blocks of rows for the kernel
inline size_t samples_together(size_t const batch_size, size_t const pixels) {
	return std::min(batch_size, (96 + pixels - 1) / pixels);
}

// Whether to compute all pixels of a line of the output together, and one output channel after the other, or all
// channels of one pixel: which one keeps the vectors full. In cycles for one line
template <typename Lines, typename Products>
bool line_by_line(size_t const channels, size_t const width, size_t const terms) {
	typename Lines::tiling const t = Lines::plan(channels, width);
	size_t constexpr call = 20, round = 12;		// cycles for a call of a kernel, and to round 8 sums
	size_t const panels = (channels+Products::width-1) / Products::width;
	size_t const blocks = (terms+batch::block_terms-1) / batch::block_terms;
	size_t const lines = terms*t.steps/2 + blocks*t.calls*call + channels*((width+7)/8)*round;
	size_t const pixels = terms*panels*width + blocks*panels*width/batch::kernel_rows*call + width*((channels+7)/8)*(round+4);
	return lines<=pixels;
}

// output[s,j,y,x] = bias[j] + sum of input[s,i, y*stride + ky*dilation - padding, x*stride + kx*dilation - padding] * weight[j,i,ky,kx]
template <unsigned nbits, unsigned es>
void convolution(	Convolution const& C, posit<nbits, es> const* input, posit<nbits, es> const* weight,
					posit<nbits, es> const* bias, posit<nbits, es>* output	) {

	using Posit = posit<nbits, es>;

	size_t const terms = C.in_channels*C.kernel_h*C.kernel_w;
	size_t const pixels = C.out_h*C.out_w;
	size_t const input_size = C.in_channels*C.in_h*C.in_w;
	size_t const output_size = C.out_channels*pixels;
	size_t const right = border_after(C, C.in_w, C.out_w, C.kernel_w);

	extent const range = range_of(input, C.batch*input_size), range_w = range_of(weight, C.out_channels*terms);
	extent const range_b = (bias != nullptr) ? range_of(bias, C.out_channels) : extent();

	with_native_type<nbits>(range, range_w, terms, range_b, [&](auto const real){
		using Real = std::remove_const_t<decltype(real)>;
		using Lines = batch::line_products<nbits, es, uint8_t, Real>;
		using Products = batch::products<nbits, es, uint8_t, Real>;

		Offsets const w_row = offsets(C.out_channels, terms);
		Offsets w_column(terms), x_column(terms);

		if(C.stride==1 && line_by_line<Lines, Products>(C.out_channels, C.out_w, terms)) {
			// Terms by rows of the kernel, as a line near the border does without some of them
			Canvas const canvas(C.in_h, C.in_w, 0, C.padding, 0, right);
			size_t const row_terms = C.in_channels*C.kernel_w;
			for(size_t ky=0, k=0; ky<C.kernel_h; ky++)
				for(size_t i=0; i<C.in_channels; i++)
					for(size_t kx=0; kx<C.kernel_w; kx++, k++) {
						w_column[k] = (i*C.kernel_h + ky)*C.kernel_w + kx;
						x_column[k] = i*canvas.image + ky*C.dilation*canvas.row + kx*C.dilation;
					}
			Lines const p({weight, w_row.data(), w_column.data()}, range_w, C.out_channels, terms, C.out_w, bias);

			std::vector<typename Lines::line> lines;
			for(size_t y=0; y<C.out_h; y++) {
				size_t first = 0, last = C.kernel_h;
				while(first<last && y + first*C.dilation < C.padding)
					first++;
				while(last>first && y + (last-1)*C.dilation >= C.padding + C.in_h)
					last--;
				lines.push_back({(static_cast<ptrdiff_t>(y)-static_cast<ptrdiff_t>(C.padding))*static_cast<ptrdiff_t>(canvas.row),
								 first*row_terms, last*row_terms, static_cast<ptrdiff_t>(y*C.out_w)});
			}

			parallel_blocks(C.batch, worth_a_task(terms)/output_size + 1, 1, [&](size_t const begin, size_t const end){
				Real* const x = workspace<Real>(canvas.size(C.in_channels));
				canvas.clear(x, C.in_channels);
				for(size_t s=begin; s<end; s++) {
					canvas.decode(input + s*input_size, C.in_channels, x);
					p.run(x, x_column.data(), batch::extent_of(input + s*input_size, input_size), lines.data(), lines.size(), output + s*output_size, pixels);
				}
			});
			return;
		}

		// One row of the product per sample and output pixel
		Canvas const canvas(C.in_h, C.in_w, C.padding, C.padding, border_after(C, C.in_h, C.out_h, C.kernel_h), right);
		for(size_t i=0, k=0; i<C.in_channels; i++)
			for(size_t ky=0; ky<C.kernel_h; ky++)
				for(size_t kx=0; kx<C.kernel_w; kx++, k++) {
					w_column[k] = k;
					x_column[k] = i*canvas.image + ky*C.dilation*canvas.row + kx*C.dilation;
				}
		Products const p({weight, w_row.data(), w_column.data()}, range_w, C.out_channels, terms, bias);

		size_t const together = samples_together(C.batch, pixels);
		Offsets x_row(together*pixels), out_row(together*pixels);
		for(size_t s=0, r=0; s<together; s++)
			for(size_t y=0; y<C.out_h; y++)
				for(size_t x=0; x<C.out_w; x++, r++) {
					x_row[r] = s*C.in_channels*canvas.image + y*C.stride*canvas.row + x*C.stride;
					out_row[r] = s*output_size + y*C.out_w + x;
				}

		size_t const samples = std::max(together, worth_a_task(terms)/output_size + 1);
		parallel_blocks(C.batch, samples, together, [&](size_t const begin, size_t const end){
			Real* const x = workspace<Real>(canvas.size(together*C.in_channels));
			canvas.clear(x, together*C.in_channels);

			for(size_t s=begin; s<end; s+=together) {
				size_t const n = std::min(together, end-s);
				canvas.decode(input + s*input_size, n*C.in_channels, x);
				p.run({x, x_row.data(), x_column.data()}, batch::extent_of(input + s*input_size, n*input_size), 0, n*pixels, {output + s*output_size, out_row.data(), static_cast<ptrdiff_t>(pixels)});
			}
		});
	});
}

// How to add the patches of the pixels that are not zero: those of `positions` neighbours in all input channels go
// to the same `vectors` of every line of the output
struct Scattering {
	size_t vectors = 0, positions = 0;
	double cycles = std::numeric_limits<double>::infinity();	// for one sample
};

// The costs are fitted to measurements of layers from 1 to 64 channels
template <typename L>
Scattering scattering(Convolution const& C, double const density) {
	Scattering best;
	if(C.dilation != 1)
		return best;

	double const inputs = static_cast<double>(C.in_channels*C.in_h*C.in_w);
	double const outputs = static_cast<double>(C.out_channels*C.out_h*C.out_w);

	for(size_t vectors=1; vectors<=batch::patch_vectors; vectors++) {
		if(C.kernel_w > vectors*L::W)
			continue;
		size_t const positions = std::min((vectors*L::W - C.kernel_w)/C.stride + 1, C.in_w);
		size_t const most = batch::patch_lines(vectors), lines = C.out_channels*C.kernel_h;
		double const groups = static_cast<double>(C.in_h * ((C.in_w+positions-1)/positions));
		double const calls = static_cast<double>((lines+most-1) / most);
		double const terms = density * static_cast<double>(C.in_channels*positions);
		// Cycles for one term in all lines. More for weights that do not stay in the level 1 cache
		bool const near = (C.in_channels*lines*vectors*L::W*sizeof(typename L::Real) <= 32*1024);
		double const steps = std::max(3 + (near ? 0.67 : 1.0)*static_cast<double>(lines*vectors), 4*calls);
		double const cycles = groups*(terms*steps + 40*calls) + 2*inputs + 8*outputs;
		if(cycles < best.cycles)
			best = {vectors, positions, cycles};
	}
	return best;
}

template <typename Real, unsigned nbits, unsigned es>
void scattered_convolution(	Convolution const& C, Scattering const& plan, posit<nbits, es> const* input, posit<nbits, es> const* weight,
							posit<nbits, es> const* bias, posit<nbits, es>* output, extent const& range_w, extent const& range_b	) {

	using Posit = posit<nbits, es>;
	using L = batch::lanes_of<Real>;

	size_t const kernel = C.kernel_h*C.kernel_w;
	size_t const pixels = C.out_h*C.out_w;
	size_t const input_size = C.in_channels*C.in_h*C.in_w;
	size_t const output_size = C.out_channels*pixels;

	size_t const m = plan.positions, step = m*C.stride, span = plan.vectors*L::W;
	size_t const blocks = (C.in_w+m-1) / m;		// of neighbours in a row of the input

	// The weight with zeros around every row, so that a vector of it can start at any of the m positions
	size_t const margin = (m-1)*C.stride, w_row = margin+span, w_channel = C.kernel_h*w_row, w_output = C.in_channels*w_channel;
	batch::buffer<Real> w(C.out_channels*w_output);
	std::fill(w.data(), w.data()+C.out_channels*w_output, Real(0));
	std::vector<double> weights(C.out_channels, 0.0);
	std::vector<Real> decoded(kernel);
	for(size_t i=0; i<C.in_channels; i++)
		for(size_t j=0; j<C.out_channels; j++) {
			batch::decode(weight + (i*C.out_channels + j)*kernel, kernel, decoded.data());
			for(size_t ky=0; ky<C.kernel_h; ky++)
				for(size_t kx=0; kx<C.kernel_w; kx++) {
					Real const x = decoded[ky*C.kernel_w + kx];
					w[j*w_output + i*w_channel + ky*w_row + margin + kx] = x;
					weights[j] += std::fabs(static_cast<double>(x));
				}
		}
	std::vector<int32_t> place(std::max<size_t>(C.in_channels*m, 8));
	for(size_t i=0, k=0; i<C.in_channels; i++)
		for(size_t a=0; a<m; a++, k++)
			place[k] = static_cast<int32_t>(i*w_channel + (m-1-a)*C.stride);

	// The output with a border for all patches, and the parts of its lines that a call of the kernel adds to
	size_t const height = std::max((C.in_h-1)*C.stride + C.kernel_h, C.padding+C.out_h);
	size_t const width = std::max((blocks-1)*step + span, C.padding+C.out_w) + 8;
	size_t const n_lines = C.out_channels*C.kernel_h, most = batch::patch_lines(plan.vectors);
	size_t const calls = (n_lines+most-1) / most;
	Offsets line(n_lines), to(n_lines);
	for(size_t j=0, l=0; j<C.out_channels; j++)
		for(size_t ky=0; ky<C.kernel_h; ky++, l++) {
			line[l] = j*w_output + ky*w_row;
			to[l] = (j*height + ky)*width;
		}

	double heaviest = 0;
	for(double const x : weights)
		batch::raise(heaviest, x);
	size_t const terms = C.in_channels*m;
	double const chain = std::min<double>(terms, batch::block_terms) + C.kernel_h*(span/step+1.0)*((terms+batch::block_terms-1)/batch::block_terms) + 4;

	parallel_blocks(C.batch, worth_a_task(kernel)/output_size + 1, 1, [&](size_t const begin, size_t const end){
		size_t const groups = C.in_h*blocks;
		Real* const sums = workspace<Real>(C.out_channels*height*width);
		std::vector<Posit> x(groups*terms), values(groups*terms+8);
		std::vector<int32_t> places(groups*terms+8);
		std::vector<Real> numbers(groups*terms+8), bound(C.out_w+8);
		std::vector<size_t> first(groups+1);
		batch::rounding<nbits, es, uint8_t, Real> round(1, (C.out_w+7)/8*8);

		for(size_t s=begin; s<end; s++) {
			// The input with its channels next to each other, and of that what is not zero
			Posit const* const in = input + s*input_size;
			for(size_t i=0; i<C.in_channels; i++)
				for(size_t y=0; y<C.in_h; y++) {
					Posit const* const from = in + (i*C.in_h + y)*C.in_w;
					Posit* const row = x.data() + y*blocks*terms + i*m;
					size_t b = 0;
					if(m == 4)
						for(; (b+1)*4<=C.in_w; b++)
							std::memcpy(static_cast<void*>(row + b*terms), from + b*4, 4*sizeof(Posit));
					else if(m == 2)
						for(; (b+1)*2<=C.in_w; b++)
							std::memcpy(static_cast<void*>(row + b*terms), from + b*2, 2*sizeof(Posit));
					for(; b<blocks; b++)
						for(size_t a=0; a<m; a++)
							row[b*terms + a] = (b*m+a<C.in_w) ? from[b*m+a] : Posit(0);
				}
			for(size_t g=0; g<groups; g++)
				first[g+1] = first[g] + batch::nonzeros(x.data() + g*terms, terms, place.data(), 0, values.data()+first[g], places.data()+first[g]);
			batch::decode(values.data(), first[groups], numbers.data());

			for(size_t j=0; j<C.out_channels; j++)
				std::fill_n(sums + j*height*width, height*width, (bias!=nullptr) ? Real(bias[j]) : Real(0));

			for(size_t c=0; c<calls; c++) {
				size_t const l = c*n_lines/calls, count = (c+1)*n_lines/calls - l;
				auto const add = batch::patch_kernel_for<L>(count, plan.vectors);
				for(size_t y=0, g=0; y<C.in_h; y++)
					for(size_t b=0; b<blocks; b++, g++)
						for(size_t k=first[g]; k<first[g+1]; k+=batch::block_terms)
							add(std::min(first[g+1]-k, batch::block_terms), numbers.data()+k, places.data()+k, w.data(), line.data()+l,
								sums + y*C.stride*width + b*step, to.data()+l);
			}

			extent const range = batch::extent_of(in, input_size);
			bool const exact_sums = batch::exact<Real>(range.largest*heaviest + range_b.largest, std::min(range.unit*range_w.unit, range_b.unit));
			for(size_t j=0; j<C.out_channels; j++) {
				Posit const c = (bias!=nullptr) ? bias[j] : Posit(0);
				if(!exact_sums)
					std::fill(bound.begin(), bound.end(), static_cast<Real>(chain*1.0001*L::unit*(range.largest*weights[j] + std::fabs(static_cast<double>(c)))));

				for(size_t y=0; y<C.out_h; y++) {
					Real const* const from = sums + (j*height + y + C.padding)*width + C.padding;
					Posit* const out = output + s*output_size + (j*C.out_h + y)*C.out_w;
					if(exact_sums) {
						batch::encode_line(from, C.out_w, out);
						continue;
					}
					ptrdiff_t const zero = 0;
					round.run(from, bound.data(), 1, C.out_w, {out, &zero, 1}, 0, nullptr, [&](size_t, size_t const column) -> Posit {
						// All terms that are not zero
						std::vector<Posit> a, b;
						for(size_t ky=0; ky<C.kernel_h; ky++)
							for(size_t kx=0; kx<C.kernel_w; kx++) {
								size_t const at_y = y+C.padding-ky, at_x = column+C.padding-kx;
								if(ky>y+C.padding || kx>column+C.padding || at_y%C.stride!=0 || at_x%C.stride!=0 || at_y/C.stride>=C.in_h || at_x/C.stride>=C.in_w)
									continue;
								for(size_t i=0; i<C.in_channels; i++) {
									Posit const d = in[(i*C.in_h + at_y/C.stride)*C.in_w + at_x/C.stride];
									if(d.iszero())
										continue;
									a.push_back(d);
									b.push_back(weight[((i*C.out_channels + j)*C.kernel_h + ky)*C.kernel_w + kx]);
								}
							}
						Offsets const all = offsets(a.size(), 1);
						return batch::settle_dot(a.data(), all.data(), b.data(), all.data(), a.size(), c);
					});
				}
			}
		}
	});
}

// The transposed convolution: the sum of input[s,i,iy,ix] * weight[i,j,ky,kx] over all terms that reach
// output[s,j,y,x], where y = iy*stride + ky*dilation - padding, x likewise. in_ and out_ in C are those of
// the transposed convolution
template <unsigned nbits, unsigned es>
void transposed_convolution(Convolution const& C, posit<nbits, es> const* input, posit<nbits, es> const* weight,
							posit<nbits, es> const* bias, posit<nbits, es>* output	) {

	using Posit = posit<nbits, es>;

	size_t const kernel = C.kernel_h*C.kernel_w;
	size_t const pixels = C.out_h*C.out_w;
	size_t const input_size = C.in_channels*C.in_h*C.in_w;
	size_t const output_size = C.out_channels*pixels;
	size_t const weight_size = C.in_channels*C.out_channels*kernel;
	size_t const s = C.stride;

	// A small input: a product of matrices whose terms are the input's pixels, with the weight inside a border
	// of zeros that covers every distance from an input pixel to an output pixel
	if(C.in_h*C.in_w*s*s < kernel) {
		size_t const before_h = (C.in_h-1)*s, before_w = (C.in_w-1)*s;		// largest distance backwards, but for the padding
		size_t const height = before_h + std::max(C.out_h+C.padding, (C.kernel_h-1)*C.dilation+1);
		size_t const width = before_w + std::max(C.out_w+C.padding, (C.kernel_w-1)*C.dilation+1);
		size_t const image = height*width;

		std::vector<Posit> w(C.in_channels*C.out_channels*image);
		for(size_t c=0; c<C.in_channels*C.out_channels; c++)
			for(size_t ky=0; ky<C.kernel_h; ky++)
				for(size_t kx=0; kx<C.kernel_w; kx++)
					w[c*image + (before_h + ky*C.dilation)*width + before_w + kx*C.dilation] = weight[c*kernel + ky*C.kernel_w + kx];

		Offsets b_row, b_column;
		std::vector<Posit> addend;
		for(size_t j=0; j<C.out_channels; j++)
			for(size_t y=0; y<C.out_h; y++)
				for(size_t x=0; x<C.out_w; x++) {
					b_row.push_back(j*image + (before_h + y + C.padding)*width + before_w + x + C.padding);
					if(bias != nullptr)
						addend.push_back(bias[j]);
				}
		for(size_t i=0; i<C.in_channels; i++)
			for(size_t iy=0; iy<C.in_h; iy++)
				for(size_t ix=0; ix<C.in_w; ix++)
					b_column.push_back(static_cast<ptrdiff_t>(i*C.out_channels*image) - static_cast<ptrdiff_t>(iy*s*width + ix*s));

		matmul(	C.batch, output_size, input_size,
				input, C.batch*input_size, offsets(C.batch, input_size), offsets(input_size, 1),
				w.data(), w.size(), b_row, b_column, (bias!=nullptr) ? addend.data() : nullptr, output, output_size	);
		return;
	}

	extent const range = range_of(input, C.batch*input_size), range_w = range_of(weight, weight_size);
	extent const range_b = (bias != nullptr) ? range_of(bias, C.out_channels) : extent();
	double const density = static_cast<double>(nonzeros_of(input, C.batch*input_size)) / static_cast<double>(C.batch*input_size);

	with_native_type<nbits>(range, range_w, C.in_channels*kernel, range_b, [&](auto const real){
		using Real = std::remove_const_t<decltype(real)>;
		using Lines = batch::line_products<nbits, es, uint8_t, Real>;
		using Products = batch::products<nbits, es, uint8_t, Real>;

		// One patch for every input that is not zero, if they are few
		Scattering const plan = scattering<batch::lanes_of<Real>>(C, density);
		double const products = static_cast<double>(C.in_channels*kernel*C.out_channels*pixels) / static_cast<double>(s*s);
		if(plan.cycles < 1.2*products / (2*batch::lanes_of<Real>::W) + 25*static_cast<double>(pixels)) {
			scattered_convolution<Real>(C, plan, input, weight, bias, output, range_w, range_b);
			return;
		}

		// The border for all pixels that are asked for
		auto border = [&](size_t const in_size, size_t const out_size, size_t const kernel_size, size_t& before, size_t& after){
			before = (kernel_size-1)*C.dilation/s;
			size_t const last = (out_size-1+C.padding)/s;
			after = (last>=in_size) ? last-in_size+1 : 0;
		};
		size_t top, bottom, left, right;
		border(C.in_h, C.out_h, C.kernel_h, top, bottom);
		border(C.in_w, C.out_w, C.kernel_w, left, right);
		Offsets const w_row = offsets(C.out_channels, kernel);

		if(s==1 && line_by_line<Lines, Products>(C.out_channels, C.out_w, C.in_channels*kernel)) {
			// Row y takes the rows y + padding - ky*dilation of the input, if they exist
			Canvas const canvas(C.in_h, C.in_w, 0, left, 0, right);
			size_t const row_terms = C.in_channels*C.kernel_w;
			size_t const terms = C.kernel_h*row_terms;
			Offsets w_column(terms), x_column(terms);
			for(size_t ky=0, k=0; ky<C.kernel_h; ky++)
				for(size_t i=0; i<C.in_channels; i++)
					for(size_t kx=0; kx<C.kernel_w; kx++, k++) {
						w_column[k] = i*C.out_channels*kernel + ky*C.kernel_w + kx;
						x_column[k] = static_cast<ptrdiff_t>(i*canvas.image + left) - static_cast<ptrdiff_t>(ky*C.dilation*canvas.row + kx*C.dilation);
					}
			Lines const p({weight, w_row.data(), w_column.data()}, range_w, C.out_channels, terms, C.out_w, bias);

			std::vector<typename Lines::line> lines;
			for(size_t y=0; y<C.out_h; y++) {
				size_t const at = y + C.padding;
				size_t first = 0, last = C.kernel_h;
				while(first<last && at >= C.in_h + first*C.dilation)
					first++;
				while(last>first && (last-1)*C.dilation > at)
					last--;
				lines.push_back({static_cast<ptrdiff_t>(at*canvas.row + C.padding), first*row_terms, last*row_terms, static_cast<ptrdiff_t>(y*C.out_w)});
			}

			parallel_blocks(C.batch, worth_a_task(terms)/output_size + 1, 1, [&](size_t const begin, size_t const end){
				Real* const x = workspace<Real>(canvas.size(C.in_channels));
				canvas.clear(x, C.in_channels);
				for(size_t n=begin; n<end; n++) {
					canvas.decode(input + n*input_size, C.in_channels, x);
					p.run(x, x_column.data(), batch::extent_of(input + n*input_size, input_size), lines.data(), lines.size(), output + n*output_size, pixels);
				}
			});
			return;
		}

		// Along one axis: an output pixel y only gets terms with y + padding - k*dilation = i*stride. So pixels
		// whose y + padding leaves the same remainder share their k, and i goes up by one from one to the next
		struct Axis {
			std::vector<size_t> out, k;				// pixels, and kernel positions
			std::vector<ptrdiff_t> first, shift;	// i = first[pixel] + shift[k]
		};
		auto split = [&](size_t const out_size, size_t const kernel_size){
			std::vector<Axis> axes(s);
			for(size_t remainder=0; remainder<s; remainder++) {
				Axis& a = axes[remainder];
				for(size_t y=0; y<out_size; y++)
					if((y+C.padding)%s == remainder) {
						a.out.push_back(y);
						a.first.push_back((y+C.padding)/s);
					}
				for(size_t k=0; k<kernel_size; k++) {
					ptrdiff_t const distance = static_cast<ptrdiff_t>(remainder) - static_cast<ptrdiff_t>(k*C.dilation);
					if(distance%static_cast<ptrdiff_t>(s) == 0) {
						a.k.push_back(k);
						a.shift.push_back(distance/static_cast<ptrdiff_t>(s));
					}
				}
			}
			return axes;
		};
		std::vector<Axis> const rows = split(C.out_h, C.kernel_h), columns = split(C.out_w, C.kernel_w);
		Canvas const canvas(C.in_h, C.in_w, top, left, bottom, right);

		// One product for every pair of remainders
		size_t const together = samples_together(C.batch, pixels);
		struct Part {
			Offsets w_column, x_column, x_row, out_row;
			size_t rows_per_sample;
			std::unique_ptr<Products> product;
		};
		std::vector<Part> parts;
		parts.reserve(s*s);
		for(Axis const& r : rows)
			for(Axis const& c : columns) {
				if(r.out.empty() || c.out.empty())
					continue;

				parts.emplace_back();
				Part& p = parts.back();
				for(size_t i=0; i<C.in_channels; i++)
					for(size_t ky=0; ky<r.k.size(); ky++)
						for(size_t kx=0; kx<c.k.size(); kx++) {
							p.w_column.push_back(i*C.out_channels*kernel + r.k[ky]*C.kernel_w + c.k[kx]);
							p.x_column.push_back(static_cast<ptrdiff_t>(i*canvas.image) + r.shift[ky]*static_cast<ptrdiff_t>(canvas.row) + c.shift[kx]);
						}
				for(size_t n=0; n<together; n++)
					for(size_t y=0; y<r.out.size(); y++)
						for(size_t x=0; x<c.out.size(); x++) {
							p.x_row.push_back((n*C.in_channels)*canvas.image + (top+r.first[y])*canvas.row + left+c.first[x]);
							p.out_row.push_back(n*output_size + r.out[y]*C.out_w + c.out[x]);
						}
				p.rows_per_sample = r.out.size()*c.out.size();
				p.product.reset(new Products({weight, w_row.data(), p.w_column.data()}, range_w, C.out_channels, p.w_column.size(), bias));
			}

		size_t const samples = std::max(together, worth_a_task(C.in_channels*kernel/(s*s))/output_size + 1);
		parallel_blocks(C.batch, samples, together, [&](size_t const begin, size_t const end){
			Real* const x = workspace<Real>(canvas.size(together*C.in_channels));
			canvas.clear(x, together*C.in_channels);

			for(size_t b=begin; b<end; b+=together) {
				size_t const n = std::min(together, end-b);
				canvas.decode(input + b*input_size, n*C.in_channels, x);
				extent const here = batch::extent_of(input + b*input_size, n*input_size);
				for(Part const& p : parts)
					p.product->run({x, p.x_row.data(), p.x_column.data()}, here, 0, n*p.rows_per_sample, {output + b*output_size, p.out_row.data(), static_cast<ptrdiff_t>(pixels)});
			}
		});
	});
}

// The gradient with respect to the weight: dweight[j,i,ky,kx] = sum of
// input[s,i, y*stride + ky*dilation - padding, x*stride + kx*dilation - padding] * delta[s,j,y,x] over all s,y,x
template <unsigned nbits, unsigned es>
void convolution_gradient(	Convolution const& C, posit<nbits, es> const* input, posit<nbits, es> const* delta,
							posit<nbits, es>* dweight	) {

	using Posit = posit<nbits, es>;
	using Sums = batch::product_sums<nbits, es, uint8_t>;

	size_t const pixels = C.out_h*C.out_w;
	size_t const kernel = C.kernel_h*C.kernel_w;
	size_t const rows = C.in_channels*kernel;
	size_t const input_size = C.in_channels*C.in_h*C.in_w;
	size_t const delta_size = C.out_channels*pixels;

	Canvas const canvas(C.in_h, C.in_w, C.padding, C.padding, border_after(C, C.in_h, C.out_h, C.kernel_h), border_after(C, C.in_w, C.out_w, C.kernel_w));

	// One row of the product per input channel and kernel position, one term per sample and pixel
	Offsets x_row(rows);
	Offsets const out_row = offsets(rows, 1), d_row = offsets(C.out_channels, pixels);
	for(size_t i=0, r=0; i<C.in_channels; i++)
		for(size_t ky=0; ky<C.kernel_h; ky++)
			for(size_t kx=0; kx<C.kernel_w; kx++, r++)
				x_row[r] = i*canvas.image + ky*C.dilation*canvas.row + kx*C.dilation;

	auto columns = [&](size_t const samples, Offsets& x_column, Offsets& d_column){
		x_column.resize(samples*pixels);
		d_column.resize(samples*pixels);
		for(size_t s=0, k=0; s<samples; s++)
			for(size_t y=0; y<C.out_h; y++)
				for(size_t x=0; x<C.out_w; x++, k++) {
					x_column[k] = s*C.in_channels*canvas.image + y*C.stride*canvas.row + x*C.stride;
					d_column[k] = s*delta_size + y*C.out_w + x;
				}
	};
	Offsets x_column, d_column;
	batch::destination<Posit> const out{dweight, out_row.data(), static_cast<ptrdiff_t>(rows)};

	// Few terms: a product of matrices
	if(C.batch*pixels < 1024) {
		size_t const terms = C.batch*pixels;
		extent const range = range_of(input, C.batch*input_size), range_d = range_of(delta, C.batch*delta_size);
		columns(C.batch, x_column, d_column);

		with_native_type<nbits>(range, range_d, terms, extent(), [&](auto const real){
			using Real = std::remove_const_t<decltype(real)>;
			Real* const x = workspace<Real>(canvas.size(C.batch*C.in_channels));
			canvas.clear(x, C.batch*C.in_channels);
			canvas.decode(input, C.batch*C.in_channels, x);

			batch::products<nbits, es, uint8_t, Real> const p({delta, d_row.data(), d_column.data()}, range_d, C.out_channels, terms);
			parallel_blocks(rows, worth_a_task(terms)/C.out_channels + 1, 64/sizeof(Posit), [&](size_t const begin, size_t const end){
				p.run({x, x_row.data(), x_column.data()}, range, begin, end, out);
			});
		});
		return;
	}

	// Many terms: every task sums over a part of the samples
	size_t const together = std::min(C.batch, (512 + pixels - 1) / pixels);

	// Without the pixels where delta is zero? In cycles for one pixel
	bool sparse = false;
	if(C.dilation==1 && Sums::short_lines(C.kernel_w)) {
		size_t const vectors = (C.kernel_w+3)/4, lines = C.in_channels*C.kernel_h;
		double const density = static_cast<double>(nonzeros_of(delta, C.batch*delta_size)) / static_cast<double>(C.batch*delta_size);
		double const all = 1.1*static_cast<double>(rows*((C.out_channels+7)/8)) + 18;
		double const some = static_cast<double>(C.out_channels) * (0.7 + density*(3.4 + 0.85*static_cast<double>(lines*vectors)));
		sparse = (some<all);
	}

	Offsets lines;							// from the corner of a patch to its rows
	std::vector<int32_t> corner;			// from the first pixel to the patch of every other one
	if(sparse) {
		for(size_t i=0; i<C.in_channels; i++)
			for(size_t ky=0; ky<C.kernel_h; ky++)
				lines.push_back(i*canvas.image + ky*canvas.row);
		corner.resize(std::max<size_t>(pixels, 8));
		for(size_t y=0, k=0; y<C.out_h; y++)
			for(size_t x=0; x<C.out_w; x++, k++)
				corner[k] = static_cast<int32_t>(y*C.stride*canvas.row + x*C.stride);
	}
	else
		columns(together, x_column, d_column);

	size_t const n_tasks = std::min(parallel_threads(), C.batch/together);
	std::vector<std::unique_ptr<Sums>> sums(n_tasks);
	parallel_for(n_tasks, [&](size_t const t){
		sums[t].reset(new Sums(rows, C.out_channels));
		double* const x = workspace<double>(canvas.size(together*C.in_channels));
		canvas.clear(x, together*C.in_channels);
		size_t const most = (sparse) ? together*pixels+8 : 0;
		std::vector<Posit> values(most);
		std::vector<int32_t> places(most);
		std::vector<double> numbers(most);

		for(size_t s=t*C.batch/n_tasks, end=(t+1)*C.batch/n_tasks; s<end; s+=together) {
			size_t const n = std::min(together, end-s);
			canvas.decode(input + s*input_size, n*C.in_channels, x);
			Posit const* const d = delta + s*delta_size;
			extent const range = batch::extent_of(input + s*input_size, n*input_size), range_d = batch::extent_of(d, n*delta_size);

			if(!sparse) {
				sums[t]->add({x, x_row.data(), x_column.data()}, range, {d, d_row.data(), d_column.data()}, range_d, n*pixels);
				continue;
			}
			for(size_t j=0; j<C.out_channels; j++) {
				size_t terms = 0;
				for(size_t m=0; m<n; m++)
					terms += batch::nonzeros(	d + m*delta_size + j*pixels, pixels, corner.data(), static_cast<int32_t>(m*C.in_channels*canvas.image),
												values.data()+terms, places.data()+terms	);
				batch::decode(values.data(), terms, numbers.data());
				sums[t]->add(j, x, range, places.data(), lines.data(), C.kernel_w, numbers.data(), range_d, terms);
			}
		}
	});
	for(size_t t=1; t<n_tasks; t++)
		sums[0]->merge(*sums[t]);

	// An entry that needs the exact sum. r is the input channel and the kernel position
	auto settle = [&](size_t const r, size_t const j) -> Posit {
		size_t const i = r/kernel, ky = r%kernel/C.kernel_w, kx = r%C.kernel_w;

		// Calls function(n, a, b) for n terms a[l*stride]*b[l] next to each other
		auto runs = [&](auto&& function){
			for(size_t s=0; s<C.batch; s++)
				for(size_t y=0; y<C.out_h; y++) {
					size_t const row = y*C.stride + ky*C.dilation;
					if(row<C.padding || row>=C.padding+C.in_h)
						continue;

					// Pixels x with 0 <= x*stride + kx*dilation - padding < in_w
					size_t const shift = kx*C.dilation;
					size_t const first = (shift>=C.padding) ? 0 : (C.padding-shift + C.stride-1) / C.stride;
					size_t const end = (C.padding+C.in_w>shift) ? std::min(C.out_w, (C.padding+C.in_w-shift + C.stride-1) / C.stride) : 0;
					if(first<end)
						function(end-first,
								 input + s*input_size + (i*C.in_h + row-C.padding)*C.in_w + first*C.stride+shift-C.padding,
								 delta + s*delta_size + (j*C.out_h + y)*C.out_w + first);
				}
		};

		Posit result;
		batch::exact_sum<nbits, es, uint8_t> sum;
		runs([&](size_t const n, Posit const* a, Posit const* b){ sum.add(n, a, C.stride, b, 1); });
		if(sum.round(result))
			return result;

		Quire<nbits, es> q;
		runs([&](size_t const n, Posit const* a, Posit const* b){
			for(size_t l=0; l<n; l++)
				q += Quire_mul(a[l*C.stride], b[l]);
		});
		return to_posit(q);
	};
	sums[0]->round(out, settle);
}

} // namespace vectors

#endif /* POSIT_BATCH_AVX2 */

// The same sums with the scalar arithmetic of the processor
namespace scalar {

namespace portable = sw::universal::posit_portable;

// Outputs that are worth a task of their own, some 20 us, if each has this many terms
inline size_t worth_a_task(size_t const terms) {
	return 1 + static_cast<size_t>(20000 / (10 + 0.16*static_cast<double>(terms)));
}

// c[i*c_row + j*c_column] = addend[j] + sum of a(i,k)*b(j,k) over k<terms, for a[a_row[i] + a_column[k]] and b likewise
template <unsigned nbits, unsigned es>
void multiply(	size_t const rows, size_t const columns, size_t const terms,
				portable::values const& a, Offsets const& a_row, Offsets const& a_column,
				portable::values const& b, Offsets const& b_row, Offsets const& b_column,
				posit<nbits, es> const* addend, posit<nbits, es>* c, size_t const c_row, size_t const c_column	) {

	using Products = portable::products<nbits, es, uint8_t>;

	Offsets out_row(rows);
	for(size_t i=0; i<rows; i++)
		out_row[i] = static_cast<ptrdiff_t>(i*c_row);
	portable::operand const A{a, a_row.data(), a_column.data()};
	ptrdiff_t const step = static_cast<ptrdiff_t>(c_column);

	if(columns > rows) {
		// Every thread prepares its own part of b
		parallel_blocks(columns, worth_a_task(terms)/rows + 1, std::max<size_t>(portable::panel_width, 64), [&](size_t const begin, size_t const end){
			Products const p({b, b_row.data()+begin, b_column.data()}, end-begin, terms, (addend!=nullptr) ? addend+begin : nullptr);
			p.run(A, 0, rows, c + begin*c_column, out_row.data(), step);
		});
	}
	else {
		Products const p({b, b_row.data(), b_column.data()}, columns, terms, addend);
		parallel_blocks(rows, worth_a_task(terms)/columns + 1, portable::kernel_rows, [&](size_t const begin, size_t const end){
			p.run(A, begin, end, c, out_row.data(), step);
		});
	}
}

template <unsigned nbits, unsigned es>
void matmul(size_t const rows, size_t const columns, size_t const terms,
			posit<nbits, es> const* a, size_t const a_row, size_t const a_column,
			posit<nbits, es> const* b, size_t const b_row, size_t const b_column,
			posit<nbits, es> const* addend, posit<nbits, es>* c	) {
	multiply<nbits, es>(rows, columns, terms,
						portable::values(a, rows*terms), offsets(rows, a_row), offsets(terms, a_column),
						portable::values(b, columns*terms), offsets(columns, b_row), offsets(terms, b_column), addend, c, columns, 1);
}

// Images with their pixels `spread` apart, inside a border of zeros
struct Canvas {
	size_t height, width, top, left, spread, row, image;

	Canvas(size_t const _height, size_t const _width, size_t const _top, size_t const _left, size_t const all_rows, size_t const all_columns, size_t const _spread=1) :
		height(_height), width(_width), top(_top), left(_left), spread(_spread), row(all_columns), image(all_rows*all_columns)
	{ }

	template <unsigned nbits, unsigned es>
	portable::values read(posit<nbits, es> const* x, size_t const n) const {
		portable::values v(n*image);
		for(size_t i=0; i<n; i++)
			for(size_t h=0; h<height; h++) {
				size_t const at = i*image + (top+h*spread)*row + left;
				if(spread == 1)
					v.put(x + (i*height + h)*width, width, at);
				else
					for(size_t w=0; w<width; w++)
						v.put(x + (i*height + h)*width + w, 1, at + w*spread);
			}
		return v;
	}
};

// A convolution and a transposed one: every output pixel is a row of a product with the weight
template <unsigned nbits, unsigned es>
void pixels_by_weights(	Convolution const& C, Canvas const& canvas, Offsets const& x_pixel, Offsets const& x_column,
						posit<nbits, es> const* input, portable::values const& weight, Offsets const& w_row, Offsets const& w_column,
						posit<nbits, es> const* bias, posit<nbits, es>* output	) {

	size_t const terms = w_column.size(), pixels = x_pixel.size(), output_size = C.out_channels*pixels;
	portable::products<nbits, es, uint8_t> const p({weight, w_row.data(), w_column.data()}, C.out_channels, terms, bias);

	parallel_blocks(C.batch, worth_a_task(terms)/output_size + 1, 1, [&](size_t const begin, size_t const end){
		Offsets out_row(pixels);
		for(size_t r=0; r<pixels; r++)
			out_row[r] = static_cast<ptrdiff_t>(r);
		for(size_t s=begin; s<end; s++) {
			portable::values const x = canvas.read(input + s*C.in_channels*C.in_h*C.in_w, C.in_channels);
			p.run({x, x_pixel.data(), x_column.data()}, 0, pixels, output + s*output_size, out_row.data(), static_cast<ptrdiff_t>(pixels));
		}
	});
}

template <unsigned nbits, unsigned es>
void convolution(	Convolution const& C, posit<nbits, es> const* input, posit<nbits, es> const* weight,
					posit<nbits, es> const* bias, posit<nbits, es>* output	) {

	size_t const terms = C.in_channels*C.kernel_h*C.kernel_w;
	Canvas const canvas(C.in_h, C.in_w, C.padding, C.padding,
						std::max(C.padding+C.in_h, (C.out_h-1)*C.stride + (C.kernel_h-1)*C.dilation + 1),
						std::max(C.padding+C.in_w, (C.out_w-1)*C.stride + (C.kernel_w-1)*C.dilation + 1)	);
	Offsets w_row, w_column, x_column, x_pixel;
	for(size_t j=0; j<C.out_channels; j++)
		w_row.push_back(static_cast<ptrdiff_t>(j*terms));
	for(size_t i=0, k=0; i<C.in_channels; i++)
		for(size_t ky=0; ky<C.kernel_h; ky++)
			for(size_t kx=0; kx<C.kernel_w; kx++, k++) {
				w_column.push_back(static_cast<ptrdiff_t>(k));
				x_column.push_back(static_cast<ptrdiff_t>(i*canvas.image + ky*C.dilation*canvas.row + kx*C.dilation));
			}
	for(size_t y=0; y<C.out_h; y++)
		for(size_t x=0; x<C.out_w; x++)
			x_pixel.push_back(static_cast<ptrdiff_t>(y*C.stride*canvas.row + x*C.stride));

	pixels_by_weights<nbits, es>(C, canvas, x_pixel, x_column, input, portable::values(weight, C.out_channels*terms), w_row, w_column, bias, output);
}

template <unsigned nbits, unsigned es>
void transposed_convolution(Convolution const& C, posit<nbits, es> const* input, posit<nbits, es> const* weight,
							posit<nbits, es> const* bias, posit<nbits, es>* output	) {

	size_t const kernel = C.kernel_h*C.kernel_w;
	size_t const top = (C.kernel_h-1)*C.dilation, left = (C.kernel_w-1)*C.dilation;
	Canvas const canvas(C.in_h, C.in_w, top, left,
						top + std::max((C.in_h-1)*C.stride + 1, C.out_h+C.padding),
						left + std::max((C.in_w-1)*C.stride + 1, C.out_w+C.padding), C.stride	);
	Offsets w_row, w_column, x_column, x_pixel;
	for(size_t j=0; j<C.out_channels; j++)
		w_row.push_back(static_cast<ptrdiff_t>(j*kernel));
	for(size_t i=0; i<C.in_channels; i++)
		for(size_t ky=0; ky<C.kernel_h; ky++)
			for(size_t kx=0; kx<C.kernel_w; kx++) {
				w_column.push_back(static_cast<ptrdiff_t>(i*C.out_channels*kernel + ky*C.kernel_w + kx));
				x_column.push_back(static_cast<ptrdiff_t>(i*canvas.image) - static_cast<ptrdiff_t>(ky*C.dilation*canvas.row + kx*C.dilation));
			}
	for(size_t y=0; y<C.out_h; y++)
		for(size_t x=0; x<C.out_w; x++)
			x_pixel.push_back(static_cast<ptrdiff_t>((top+y+C.padding)*canvas.row + left+x+C.padding));

	pixels_by_weights<nbits, es>(C, canvas, x_pixel, x_column, input, portable::values(weight, C.in_channels*C.out_channels*kernel), w_row, w_column, bias, output);
}

// The gradient with respect to the weight: dweight[j,i,ky,kx] = sum of
// input[s,i, y*stride + ky*dilation - padding, x*stride + kx*dilation - padding] * delta[s,j,y,x] over all s,y,x
template <unsigned nbits, unsigned es>
void convolution_gradient(	Convolution const& C, posit<nbits, es> const* input, posit<nbits, es> const* delta,
							posit<nbits, es>* dweight	) {

	size_t const pixels = C.out_h*C.out_w;
	Canvas const canvas(C.in_h, C.in_w, C.padding, C.padding,
						std::max(C.padding+C.in_h, (C.out_h-1)*C.stride + (C.kernel_h-1)*C.dilation + 1),
						std::max(C.padding+C.in_w, (C.out_w-1)*C.stride + (C.kernel_w-1)*C.dilation + 1)	);
	Offsets d_row, d_column, x_row, x_column;
	for(size_t j=0; j<C.out_channels; j++)
		d_row.push_back(static_cast<ptrdiff_t>(j*pixels));
	for(size_t s=0; s<C.batch; s++)
		for(size_t y=0; y<C.out_h; y++)
			for(size_t x=0; x<C.out_w; x++) {
				d_column.push_back(static_cast<ptrdiff_t>((s*C.out_channels*C.out_h + y)*C.out_w + x));
				x_column.push_back(static_cast<ptrdiff_t>(s*C.in_channels*canvas.image + y*C.stride*canvas.row + x*C.stride));
			}
	for(size_t i=0; i<C.in_channels; i++)
		for(size_t ky=0; ky<C.kernel_h; ky++)
			for(size_t kx=0; kx<C.kernel_w; kx++)
				x_row.push_back(static_cast<ptrdiff_t>(i*canvas.image + ky*C.dilation*canvas.row + kx*C.dilation));

	portable::values const x = canvas.read(input, C.batch*C.in_channels), d(delta, C.batch*C.out_channels*pixels);
	size_t const columns = x_row.size();

	// Threads share the kernel positions, or the output channels
	portable::operand const A{d, d_row.data(), d_column.data()};
	Offsets to(C.out_channels);
	for(size_t j=0; j<C.out_channels; j++)
		to[j] = static_cast<ptrdiff_t>(j*columns);
	size_t const terms = d_column.size();
	parallel_blocks(columns, worth_a_task(terms)/C.out_channels + 1, portable::panel_width, [&](size_t const begin, size_t const end){
		portable::products<nbits, es, uint8_t> const p({x, x_row.data()+begin, x_column.data()}, end-begin, terms);
		p.run(A, 0, C.out_channels, dweight+begin, to.data(), 1);
	});
}

} // namespace scalar

// Whether the functions below exist for a posit
template <unsigned nbits, unsigned es>
constexpr bool has_products = scalar::portable::supported<nbits, es>;

#if POSIT_BATCH_AVX2

// Whether to call the version with AVX2: it exists for the posit, and this processor can run it
template <unsigned nbits, unsigned es>
bool use_vectors() {
	if constexpr(batch::vectorizable<nbits, es, uint8_t>)
		return batch::available();
	else
		return false;
}

#define POSITNN_CHOOSE(function, ...)								\
	if constexpr(batch::vectorizable<nbits, es, uint8_t>) {			\
		if(use_vectors<nbits, es>()) {								\
			vectors::function<nbits, es>(__VA_ARGS__);				\
			return;													\
		}															\
	}																\
	scalar::function<nbits, es>(__VA_ARGS__)

#else

#define POSITNN_CHOOSE(function, ...) scalar::function<nbits, es>(__VA_ARGS__)

#endif /* POSIT_BATCH_AVX2 */

// The functions on the processor
namespace processor {

// c[i*columns + j] = addend[j] + sum of a[i*a_row + k*a_column]*b[j*b_row + k*b_column] over k<terms
template <unsigned nbits, unsigned es>
void matmul(size_t const rows, size_t const columns, size_t const terms,
			posit<nbits, es> const* a, size_t const a_row, size_t const a_column,
			posit<nbits, es> const* b, size_t const b_row, size_t const b_column,
			posit<nbits, es> const* addend, posit<nbits, es>* c	) {
	POSITNN_CHOOSE(matmul, rows, columns, terms, a, a_row, a_column, b, b_row, b_column, addend, c);
}

template <unsigned nbits, unsigned es>
void convolution(	Convolution const& C, posit<nbits, es> const* input, posit<nbits, es> const* weight,
					posit<nbits, es> const* bias, posit<nbits, es>* output	) {
	POSITNN_CHOOSE(convolution, C, input, weight, bias, output);
}

template <unsigned nbits, unsigned es>
void transposed_convolution(Convolution const& C, posit<nbits, es> const* input, posit<nbits, es> const* weight,
							posit<nbits, es> const* bias, posit<nbits, es>* output	) {
	POSITNN_CHOOSE(transposed_convolution, C, input, weight, bias, output);
}

// The gradient with respect to the weight
template <unsigned nbits, unsigned es>
void convolution_gradient(	Convolution const& C, posit<nbits, es> const* input, posit<nbits, es> const* delta,
							posit<nbits, es>* dweight	) {
	POSITNN_CHOOSE(convolution_gradient, C, input, delta, dweight);
}

#undef POSITNN_CHOOSE

} // namespace processor

// Another way to compute them, for example on a graphics card. A program may set one for each posit type; it has to
// return the same bits, and may call the functions of the processor when they are faster
template <unsigned nbits, unsigned es>
struct Accelerator {
	using P = posit<nbits, es>;
	virtual ~Accelerator() = default;
	virtual void matmul(size_t rows, size_t columns, size_t terms, P const* a, size_t a_row, size_t a_column,
						P const* b, size_t b_row, size_t b_column, P const* addend, P* c) = 0;
	virtual void convolution(Convolution const& C, P const* input, P const* weight, P const* bias, P* output) = 0;
	virtual void transposed_convolution(Convolution const& C, P const* input, P const* weight, P const* bias, P* output) = 0;
	virtual void convolution_gradient(Convolution const& C, P const* input, P const* delta, P* dweight) = 0;
};

template <unsigned nbits, unsigned es>
inline Accelerator<nbits, es>* accelerator = nullptr;

// c[i*columns + j] = addend[j] + sum of a[i*a_row + k*a_column]*b[j*b_row + k*b_column] over k<terms
template <unsigned nbits, unsigned es>
void matmul(size_t const rows, size_t const columns, size_t const terms,
			posit<nbits, es> const* a, size_t const a_row, size_t const a_column,
			posit<nbits, es> const* b, size_t const b_row, size_t const b_column,
			posit<nbits, es> const* addend, posit<nbits, es>* c	) {
	if(accelerator<nbits, es> != nullptr)
		accelerator<nbits, es>->matmul(rows, columns, terms, a, a_row, a_column, b, b_row, b_column, addend, c);
	else
		processor::matmul<nbits, es>(rows, columns, terms, a, a_row, a_column, b, b_row, b_column, addend, c);
}

template <unsigned nbits, unsigned es>
void convolution(	Convolution const& C, posit<nbits, es> const* input, posit<nbits, es> const* weight,
					posit<nbits, es> const* bias, posit<nbits, es>* output	) {
	if(accelerator<nbits, es> != nullptr)
		accelerator<nbits, es>->convolution(C, input, weight, bias, output);
	else
		processor::convolution<nbits, es>(C, input, weight, bias, output);
}

template <unsigned nbits, unsigned es>
void transposed_convolution(Convolution const& C, posit<nbits, es> const* input, posit<nbits, es> const* weight,
							posit<nbits, es> const* bias, posit<nbits, es>* output	) {
	if(accelerator<nbits, es> != nullptr)
		accelerator<nbits, es>->transposed_convolution(C, input, weight, bias, output);
	else
		processor::transposed_convolution<nbits, es>(C, input, weight, bias, output);
}

// The gradient with respect to the weight
template <unsigned nbits, unsigned es>
void convolution_gradient(	Convolution const& C, posit<nbits, es> const* input, posit<nbits, es> const* delta,
							posit<nbits, es>* dweight	) {
	if(accelerator<nbits, es> != nullptr)
		accelerator<nbits, es>->convolution_gradient(C, input, delta, dweight);
	else
		processor::convolution_gradient<nbits, es>(C, input, delta, dweight);
}

// output[i] = sum of input[i*step + l*inc] over l<n, for i<size
template <unsigned nbits, unsigned es>
void sums(	size_t const size, posit<nbits, es> const* input, size_t const step,
			size_t const n, size_t const inc, posit<nbits, es>* output	) {
	parallel_blocks(size, 1 + 40000/(n+1), 1, [&](size_t const begin, size_t const end){
		for(size_t i=begin; i<end; i++)
			output[i] = batch::fused_sum(n, input + i*step, inc);
	});
}

// output[n] = sum of a[m]*b[m] over the elements m of line n along an axis of axis_size elements, stride apart
template <unsigned nbits, unsigned es>
void dots(	size_t const size, posit<nbits, es> const* a, posit<nbits, es> const* b,
			size_t const axis_size, size_t const stride, posit<nbits, es>* output	) {
	parallel_blocks(size, 1 + 20000/(axis_size+1), 1, [&](size_t const begin, size_t const end){
		for(size_t n=begin; n<end; n++) {
			size_t const m = n/stride*axis_size*stride + n%stride;
			output[n] = batch::fdp(axis_size, a+m, stride, b+m, stride);
		}
	});
}

#else

// Only declared: no code calls them

template <unsigned nbits, unsigned es>
constexpr bool has_products = false;

template <unsigned nbits, unsigned es>
void matmul(size_t rows, size_t columns, size_t terms,
			posit<nbits, es> const* a, size_t a_row, size_t a_column,
			posit<nbits, es> const* b, size_t b_row, size_t b_column,
			posit<nbits, es> const* addend, posit<nbits, es>* c);

template <unsigned nbits, unsigned es>
void convolution(Convolution const& C, posit<nbits, es> const* input, posit<nbits, es> const* weight, posit<nbits, es> const* bias, posit<nbits, es>* output);

template <unsigned nbits, unsigned es>
void transposed_convolution(Convolution const& C, posit<nbits, es> const* input, posit<nbits, es> const* weight, posit<nbits, es> const* bias, posit<nbits, es>* output);

template <unsigned nbits, unsigned es>
void convolution_gradient(Convolution const& C, posit<nbits, es> const* input, posit<nbits, es> const* delta, posit<nbits, es>* dweight);

template <unsigned nbits, unsigned es>
void sums(size_t size, posit<nbits, es> const* input, size_t step, size_t n, size_t inc, posit<nbits, es>* output);

template <unsigned nbits, unsigned es>
void dots(size_t size, posit<nbits, es> const* a, posit<nbits, es> const* b, size_t axis_size, size_t stride, posit<nbits, es>* output);

#endif

} // namespace vectorized

#endif /* PRODUCTS_HPP */
