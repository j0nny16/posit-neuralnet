#ifndef PRODUCTS_HPP
#define PRODUCTS_HPP

// Matrix products, convolutions and their gradients on decoded posits, with the vector code of the posit
// library (universal/number/posit/batch.hpp) and LL_THREADS threads.
//
// Every output is the exact sum of its products rounded once: what the loops with quires in matrix.hpp,
// convolution.hpp and transposed_convolution.hpp compute, bit for bit. Those loops remain for posits without
// vector code, for processors without AVX2, for QUIRE_MODE=0, which rounds every product, and for
// POSITNN_VECTORIZED=0.

// General headers
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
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

#if POSITNN_VECTORIZED && defined(QUIRE_MODE) && QUIRE_MODE!=0 && POSIT_BATCH_AVX2

namespace batch = sw::universal::posit_batch;

template <unsigned nbits, unsigned es>
constexpr bool has_products = batch::vectorizable<nbits, es, uint8_t>;

inline bool available() {
	return batch::available();
}

using Values = batch::buffer<double>;
using Offsets = std::vector<ptrdiff_t>;

// Rows or samples that are worth a task of their own, some 20 us, if each has this many outputs of this many terms
inline size_t worth_a_task(size_t const outputs, size_t const terms) {
	return 1 + static_cast<size_t>(20000 / (static_cast<double>(outputs) * (1 + 0.05*static_cast<double>(terms)) + 1));
}

// Values of n posits. Returns the largest magnitude, infinity if there is a NaR
template <unsigned nbits, unsigned es>
double decode_all(posit<nbits, es> const* x, size_t const n, double* y) {
	std::atomic<double> largest{0};

	parallel_blocks(n, 2*arrays::block, 64, [&](size_t const begin, size_t const end){
		double const here = batch::decode(x+begin, end-begin, y+begin);
		double seen = largest.load(std::memory_order_relaxed);
		while(here>seen && !largest.compare_exchange_weak(seen, here, std::memory_order_relaxed)) { }
	});

	return largest.load(std::memory_order_relaxed);
}

// A matrix product: c(i,j) = addend(j) + sum of a(i,k)*b(j,k) over k<terms.
// a(i,k) = a[i*a_row + k*a_column], b(j,k) = b[j*b_row + k*b_column], both without gaps, and c is stored by rows
template <unsigned nbits, unsigned es>
void matmul(size_t const rows, size_t const columns, size_t const terms,
			posit<nbits, es> const* a, size_t const a_row, size_t const a_column,
			posit<nbits, es> const* b, size_t const b_row, size_t const b_column,
			posit<nbits, es> const* addend, posit<nbits, es>* c) {

	using Products = batch::products<nbits, es, uint8_t, double>;

	Values x(rows*terms), y(columns*terms), z(columns);
	double const largest = decode_all(a, rows*terms, x.data());
	decode_all(b, columns*terms, y.data());
	if(addend != nullptr)
		batch::decode(addend, columns, z.data());

	auto offsets = [](size_t const n, size_t const step){
		Offsets o(n);
		for(size_t i=0; i<n; i++)
			o[i] = static_cast<ptrdiff_t>(i*step);
		return o;
	};
	Offsets const x_row = offsets(rows, a_row), x_column = offsets(terms, a_column);
	Offsets const y_row = offsets(columns, b_row), y_column = offsets(terms, b_column);
	Offsets const c_row = offsets(rows, columns);
	batch::operand<double> const A{x.data(), x_row.data(), x_column.data()};

	size_t constexpr width = Products::width;

	// Threads share the longer side of the output. With columns, each one also prepares its own part of b
	if(columns>rows && columns>=2*width*parallel_threads()) {
		parallel_blocks(columns, worth_a_task(rows, terms), width, [&](size_t const begin, size_t const end){
			Products const p({y.data(), y_row.data()+begin, y_column.data()}, end-begin, terms, (addend!=nullptr) ? z.data()+begin : nullptr);
			p.run(A, largest, 0, rows, c+begin, c_row.data(), 1);
		});
	}
	else {
		Products const p({y.data(), y_row.data(), y_column.data()}, columns, terms, (addend!=nullptr) ? z.data() : nullptr);
		parallel_blocks(rows, worth_a_task(columns, terms), batch::kernel_rows, [&](size_t const begin, size_t const end){
			p.run(A, largest, begin, end, c, c_row.data(), 1);
		});
	}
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

	// Values of n images. The border of y is zero already. Returns the largest magnitude
	template <unsigned nbits, unsigned es>
	double decode(posit<nbits, es> const* x, size_t const n, double* y) const {
		if(image == height*width)
			return batch::decode(x, n*image, y);

		double largest = 0;
		for(size_t i=0; i<n; i++)
			for(size_t h=0; h<height; h++)
				largest = std::max(largest, batch::decode(x + (i*height + h)*width, width, y + i*image + (top+h)*row + left));
		return largest;
	}
};

// Border behind the input along one axis, for the last position of the kernel at the last output pixel
inline size_t border_after(Convolution const& C, size_t const in_size, size_t const out_size, size_t const kernel_size) {
	size_t const needed = (out_size-1)*C.stride + (kernel_size-1)*C.dilation + 1;
	return (needed>C.padding+in_size) ? needed-C.padding-in_size : 0;
}

inline void clear(Values& x, size_t const n) {
	std::fill(x.data(), x.data()+n, 0.0);
}

// Samples whose outputs make at least two blocks of rows for the kernel
inline size_t samples_together(size_t const batch_size, size_t const pixels) {
	return std::min(batch_size, (96 + pixels - 1) / pixels);
}

// output[s,j,y,x] = bias[j] + sum of input[s,i, y*stride + ky*dilation - padding, x*stride + kx*dilation - padding] * weight[j,i,ky,kx]
template <unsigned nbits, unsigned es>
void convolution(	Convolution const& C, posit<nbits, es> const* input, posit<nbits, es> const* weight,
					posit<nbits, es> const* bias, posit<nbits, es>* output	) {

	size_t const terms = C.in_channels*C.kernel_h*C.kernel_w;
	size_t const pixels = C.out_h*C.out_w;
	Canvas const canvas(C.in_h, C.in_w, C.padding, C.padding, border_after(C, C.in_h, C.out_h, C.kernel_h), border_after(C, C.in_w, C.out_w, C.kernel_w));

	Values w(C.out_channels*terms), z(C.out_channels);
	decode_all(weight, C.out_channels*terms, w.data());
	if(bias != nullptr)
		batch::decode(bias, C.out_channels, z.data());

	Offsets w_row(C.out_channels), w_column(terms), x_column(terms);
	for(size_t j=0; j<C.out_channels; j++)
		w_row[j] = j*terms;
	for(size_t i=0, k=0; i<C.in_channels; i++)
		for(size_t ky=0; ky<C.kernel_h; ky++)
			for(size_t kx=0; kx<C.kernel_w; kx++, k++) {
				w_column[k] = k;
				x_column[k] = i*canvas.image + ky*C.dilation*canvas.row + kx*C.dilation;
			}

	batch::products<nbits, es, uint8_t, double> const p({w.data(), w_row.data(), w_column.data()}, C.out_channels, terms, (bias!=nullptr) ? z.data() : nullptr);

	// One row of the product per sample and output pixel
	size_t const together = samples_together(C.batch, pixels);
	Offsets x_row(together*pixels), out_row(together*pixels);
	for(size_t s=0, r=0; s<together; s++)
		for(size_t y=0; y<C.out_h; y++)
			for(size_t x=0; x<C.out_w; x++, r++) {
				x_row[r] = s*C.in_channels*canvas.image + y*C.stride*canvas.row + x*C.stride;
				out_row[r] = s*C.out_channels*pixels + y*C.out_w + x;
			}

	size_t const samples = std::max(together, worth_a_task(pixels*C.out_channels, terms));
	parallel_blocks(C.batch, samples, together, [&](size_t const begin, size_t const end){
		Values x(together*C.in_channels*canvas.image);
		clear(x, together*C.in_channels*canvas.image);

		for(size_t s=begin; s<end; s+=together) {
			size_t const n = std::min(together, end-s);
			double const largest = canvas.decode(input + s*C.in_channels*C.in_h*C.in_w, n*C.in_channels, x.data());
			p.run({x.data(), x_row.data(), x_column.data()}, largest, 0, n*pixels, output + s*C.out_channels*pixels, out_row.data(), pixels);
		}
	});
}

// The transposed convolution: the sum of input[s,i,iy,ix] * weight[i,j,ky,kx] over all terms that reach
// output[s,j,y,x], where y = iy*stride + ky*dilation - padding, x likewise. in_ and out_ in C are those of
// the transposed convolution
template <unsigned nbits, unsigned es>
void transposed_convolution(Convolution const& C, posit<nbits, es> const* input, posit<nbits, es> const* weight,
							posit<nbits, es> const* bias, posit<nbits, es>* output	) {

	using Products = batch::products<nbits, es, uint8_t, double>;

	size_t const kernel = C.kernel_h*C.kernel_w;
	size_t const pixels = C.out_h*C.out_w;
	size_t const s = C.stride;

	// Along one axis: an output pixel y only gets terms with y + padding - k*dilation = i*stride. So pixels
	// whose y + padding leaves the same remainder share their k, and i goes up by one from one to the next
	struct Axis {
		std::vector<size_t> out, k;			// pixels, and kernel positions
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

	// The border for all i that are asked for
	auto border = [&](size_t const in_size, size_t const out_size, size_t const kernel_size, size_t& before, size_t& after){
		before = (kernel_size-1)*C.dilation/s;
		size_t const last = (out_size-1+C.padding)/s;
		after = (last>=in_size) ? last-in_size+1 : 0;
	};
	size_t top, bottom, left, right;
	border(C.in_h, C.out_h, C.kernel_h, top, bottom);
	border(C.in_w, C.out_w, C.kernel_w, left, right);
	Canvas const canvas(C.in_h, C.in_w, top, left, bottom, right);

	Values w(C.in_channels*C.out_channels*kernel), z(C.out_channels);
	decode_all(weight, C.in_channels*C.out_channels*kernel, w.data());
	if(bias != nullptr)
		batch::decode(bias, C.out_channels, z.data());

	Offsets w_row(C.out_channels);
	for(size_t j=0; j<C.out_channels; j++)
		w_row[j] = j*kernel;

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
						p.out_row.push_back(n*C.out_channels*pixels + r.out[y]*C.out_w + c.out[x]);
					}
			p.rows_per_sample = r.out.size()*c.out.size();
			p.product.reset(new Products({w.data(), w_row.data(), p.w_column.data()}, C.out_channels, p.w_column.size(), (bias!=nullptr) ? z.data() : nullptr));
		}

	size_t const samples = std::max(together, worth_a_task(pixels*C.out_channels, C.in_channels*kernel/(s*s)));
	parallel_blocks(C.batch, samples, together, [&](size_t const begin, size_t const end){
		Values x(together*C.in_channels*canvas.image);
		clear(x, together*C.in_channels*canvas.image);

		for(size_t b=begin; b<end; b+=together) {
			size_t const n = std::min(together, end-b);
			double const largest = canvas.decode(input + b*C.in_channels*C.in_h*C.in_w, n*C.in_channels, x.data());
			for(Part const& p : parts)
				p.product->run({x.data(), p.x_row.data(), p.x_column.data()}, largest, 0, n*p.rows_per_sample, output + b*C.out_channels*pixels, p.out_row.data(), pixels);
		}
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
	Offsets x_row(rows), out_row(rows), d_row(C.out_channels);
	for(size_t i=0, r=0; i<C.in_channels; i++)
		for(size_t ky=0; ky<C.kernel_h; ky++)
			for(size_t kx=0; kx<C.kernel_w; kx++, r++) {
				x_row[r] = i*canvas.image + ky*C.dilation*canvas.row + kx*C.dilation;
				out_row[r] = r;
			}
	for(size_t j=0; j<C.out_channels; j++)
		d_row[j] = j*pixels;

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

	// Few terms: a product of matrices
	if(C.batch*pixels < 1024) {
		Values x(C.batch*C.in_channels*canvas.image), d(C.batch*delta_size);
		clear(x, C.batch*C.in_channels*canvas.image);
		double const largest = canvas.decode(input, C.batch*C.in_channels, x.data());
		decode_all(delta, C.batch*delta_size, d.data());
		columns(C.batch, x_column, d_column);

		batch::products<nbits, es, uint8_t, double> const p({d.data(), d_row.data(), d_column.data()}, C.out_channels, C.batch*pixels);
		parallel_blocks(rows, worth_a_task(C.out_channels, C.batch*pixels), batch::kernel_rows, [&](size_t const begin, size_t const end){
			p.run({x.data(), x_row.data(), x_column.data()}, largest, begin, end, dweight, out_row.data(), rows);
		});
		return;
	}

	// Many terms: every task sums over a part of the samples
	size_t const together = std::min(C.batch, (512 + pixels - 1) / pixels);
	columns(together, x_column, d_column);

	size_t const n_tasks = std::min(parallel_threads(), C.batch/together);
	std::vector<std::unique_ptr<Sums>> sums(n_tasks);
	parallel_for(n_tasks, [&](size_t const t){
		sums[t].reset(new Sums(rows, C.out_channels));
		Values x(together*C.in_channels*canvas.image), d(together*delta_size);
		clear(x, together*C.in_channels*canvas.image);

		for(size_t s=t*C.batch/n_tasks, end=(t+1)*C.batch/n_tasks; s<end; s+=together) {
			size_t const n = std::min(together, end-s);
			double const largest = canvas.decode(input + s*input_size, n*C.in_channels, x.data());
			batch::decode(delta + s*delta_size, n*delta_size, d.data());
			sums[t]->add({x.data(), x_row.data(), x_column.data()}, largest, {d.data(), d_row.data(), d_column.data()}, n*pixels);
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
	sums[0]->round(dweight, out_row.data(), rows, settle);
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

inline bool available() {
	return false;
}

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
