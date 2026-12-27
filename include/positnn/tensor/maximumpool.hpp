#ifndef MAXIMUMPOOL_HPP
#define MAXIMUMPOOL_HPP

#ifdef LL_THREADS
	#if LL_THREADS>1
		#define USING_LL_THREADS
	#endif
#endif /* LL_THREADS */

// General headers
#ifdef USING_LL_THREADS
#include <thread>
#endif /* USING_LL_THREADS */
#include <algorithm>
#include <universal/number/posit/posit.hpp>
#include <unordered_map>
#include <utility>
#include <vector>

// Custom headers
#include "StdTensor.hpp"
#include "Window.hpp"
#include "../utils/arrays.hpp"
#include "../utils/parallel.hpp"
#include "../utils/Quire.hpp"

// Namespaces
using namespace sw::universal;

#if POSITNN_VECTORIZED && POSIT_BATCH_AVX2

// Element k of a row of eight windows that are stride apart: p[k + x*stride] for x<8, as sign-extended encodings.
// Reads nothing behind the last window
template <size_t stride, unsigned nbits, unsigned es>
POSIT_AVX2_INLINE __m256i window_column(posit<nbits, es> const* const p, size_t const k) {
	namespace batch = sw::universal::posit_batch;

	if constexpr(stride == 1)
		return batch::load_encodings<nbits>(p+k);
	else {
		static_assert(stride == 2);
		// From pairs of neighbours: the left ones for k=0, or else the right ones
		bool const left = (k==0);
		void const* const from = (left) ? p : p+k-1;
		if constexpr(nbits == 32) {
			__m256 const a = _mm256_loadu_ps(static_cast<float const*>(from)), b = _mm256_loadu_ps(static_cast<float const*>(from)+8);
			__m256 const x = (left) ? _mm256_shuffle_ps(a, b, 0x88) : _mm256_shuffle_ps(a, b, 0xDD);
			return _mm256_permute4x64_epi64(_mm256_castps_si256(x), 0xD8);
		}
		else {
			__m256i x;
			if constexpr(nbits == 8)
				x = _mm256_cvtepi16_epi32(_mm_loadu_si128(static_cast<__m128i const*>(from)));
			else
				x = _mm256_loadu_si256(static_cast<__m256i const*>(from));
			return _mm256_srai_epi32((left) ? _mm256_slli_epi32(x, 32-nbits) : _mm256_slli_epi32(x, 32-2*nbits), 32-nbits);
		}
	}
}

// The maxima of eight windows next to each other. Rows of in are row elements apart. The positions idx count from
// at, the first window's corner, in an image with rows of width elements. Of equal maxima, the first one counts
template <size_t kernel_size, size_t stride, unsigned nbits, unsigned es>
POSIT_AVX2_INLINE void maximum_of_eight(posit<nbits, es> const* const in, size_t const row, size_t const width,
										size_t const at, posit<nbits, es>* const out, size_t* const idx	) {
	namespace batch = sw::universal::posit_batch;

	__m256i largest = window_column<stride>(in, 0);
	__m256i position = _mm256_setzero_si256();
	for(size_t m=0; m<kernel_size; m++)
		for(size_t k=(m==0) ? 1 : 0; k<kernel_size; k++) {
			__m256i const x = window_column<stride>(in + m*row, k);
			__m256i const larger = _mm256_cmpgt_epi32(x, largest);
			largest = _mm256_max_epi32(largest, x);
			position = _mm256_blendv_epi8(position, _mm256_set1_epi32(static_cast<int>(m*width + k)), larger);
		}
	batch::store_encodings<nbits>(out, largest);

	if(idx != NULL) {
		__m256i const steps = _mm256_mullo_epi32(_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7), _mm256_set1_epi32(static_cast<int>(stride)));
		__m256i const first = _mm256_set1_epi64x(static_cast<long long>(at));
		position = _mm256_add_epi32(position, steps);
		_mm256_storeu_si256(reinterpret_cast<__m256i*>(idx), _mm256_add_epi64(first, _mm256_cvtepi32_epi64(_mm256_castsi256_si128(position))));
		_mm256_storeu_si256(reinterpret_cast<__m256i*>(idx+4), _mm256_add_epi64(first, _mm256_cvtepi32_epi64(_mm256_extracti128_si256(position, 1))));
	}
}

// All windows of the images first <= n < last out of input[images, height, width], of in_size posits
template <size_t kernel_size, size_t stride, unsigned nbits, unsigned es>
POSIT_AVX2 void maximum_of_images(	posit<nbits, es> const* const input, size_t const in_size, size_t const height, size_t const width,
									size_t const first, size_t const last, posit<nbits, es>* const output, size_t* const max_idx	) {
	static_assert(sizeof(size_t) == 8);
	size_t const out_h = (height-kernel_size)/stride + 1, out_w = (width-kernel_size)/stride + 1;
	size_t const end = last*out_h*out_w;
	size_t constexpr span = 7*stride + kernel_size;		// elements in a row of eight windows

	for(size_t n=first, o=first*out_h*out_w; n<last; n++)
		for(size_t y=0; y<out_h; y++, o+=out_w)
			for(size_t x=0; x<out_w; x+=8) {
				size_t const corner = (n*height + y*stride)*width + x*stride;
				size_t* const idx = (max_idx!=NULL) ? max_idx+o+x : NULL;

				// Windows behind the end of the row make no sense, but do no harm: the next row replaces their results
				if(o+x+8<=end && corner + (kernel_size-1)*width + span <= in_size)
					maximum_of_eight<kernel_size, stride>(input+corner, width, width, corner, output+o+x, idx);
				else {
					size_t const count = std::min<size_t>(8, out_w-x);
					posit<nbits, es> part[kernel_size*span], out[8];
					size_t at[8];
					for(size_t m=0; m<kernel_size; m++)
						std::copy_n(input + corner + m*width, (count-1)*stride + kernel_size, part + m*span);
					maximum_of_eight<kernel_size, stride>(part, span, width, corner, out, at);
					std::copy_n(out, count, output+o+x);
					if(idx != NULL)
						std::copy_n(at, count, idx);
				}
			}
}

#endif /* POSITNN_VECTORIZED && POSIT_BATCH_AVX2 */

// The same for windows of any size, one after another and without vector code
template <unsigned nbits, unsigned es>
void maximum_of_images(	size_t const kernel_size, size_t const stride, posit<nbits, es> const* const input, size_t const height, size_t const width,
						size_t const first, size_t const last, posit<nbits, es>* output, size_t* max_idx	) {

	size_t const out_h = (height-kernel_size)/stride + 1, out_w = (width-kernel_size)/stride + 1;
	output += first*out_h*out_w;
	if(max_idx != NULL)
		max_idx += first*out_h*out_w;

	for(size_t n=first; n<last; n++)
		for(size_t y=0; y<out_h; y++)
			for(size_t x=0; x<out_w; x++) {
				size_t const corner = (n*height + y*stride)*width + x*stride;
				size_t position = corner;
				posit<nbits, es> largest = input[corner];
				for(size_t m=0; m<kernel_size; m++)
					for(size_t k=0; k<kernel_size; k++) {
						size_t const i = corner + m*width + k;
						bool const larger = largest < input[i];
						largest = (larger) ? input[i] : largest;
						position = (larger) ? i : position;
					}
				*output++ = largest;
				if(max_idx != NULL)
					*max_idx++ = position;
			}
}

// Maximum pooling without padding, with vector code for the usual windows. It needs no Window. Returns false if the
// output has to be computed otherwise
template <unsigned nbits, unsigned es>
bool maximumpool2d_vectorized(	StdTensor<posit<nbits, es>> const& input,
								size_t const kernel_size, size_t const stride, size_t const padding,
								std::vector<size_t>* max_idx, Window const* w,
								StdTensor<posit<nbits, es>>& output	) {
#if POSITNN_VECTORIZED
	using Posit = posit<nbits, es>;

	if(padding!=0 || kernel_size==0 || (w!=NULL && w->initialized) || input.empty())
		return false;

	size_t const images = input.shape()[0]*input.shape()[1];
	size_t const height = input.shape()[2], width = input.shape()[3];
	if(height<kernel_size || width<kernel_size)
		return false;

	void (*compute)(Posit const*, size_t, size_t, size_t, size_t, size_t, Posit*, size_t*) = NULL;
#if POSIT_BATCH_AVX2
	if constexpr(arrays::is_native<Posit>) {
		if(sw::universal::posit_batch::available() && height*width<(size_t(1)<<30)) {
			if(kernel_size==2 && stride==2)
				compute = &maximum_of_images<2, 2, nbits, es>;
			else if(kernel_size==3 && stride==2)
				compute = &maximum_of_images<3, 2, nbits, es>;
			else if(kernel_size==2 && stride==1)
				compute = &maximum_of_images<2, 1, nbits, es>;
			else if(kernel_size==3 && stride==1)
				compute = &maximum_of_images<3, 1, nbits, es>;
		}
	}
#endif /* POSIT_BATCH_AVX2 */

	output = StdTensor<Posit>({input.shape()[0], input.shape()[1], (height-kernel_size)/stride + 1, (width-kernel_size)/stride + 1});
	size_t* idx = NULL;
	if(max_idx != NULL) {
		max_idx->resize(output.size());
		idx = max_idx->data();
	}

	size_t const pixels = ((compute!=NULL) ? 8 : 1)*arrays::block;		// that are worth a task
	parallel_blocks(images, 1 + pixels/(height*width), 1, [&](size_t const begin, size_t const end){
		if(compute != NULL)
			compute(input.data(), input.size(), height, width, begin, end, output.data(), idx);
		else
			maximum_of_images(kernel_size, stride, input.data(), height, width, begin, end, output.data(), idx);
	});
	return true;
#else
	return false;
#endif /* POSITNN_VECTORIZED */
}

template <unsigned nbits, unsigned es>
void do_maxpool2d(	StdTensor<posit<nbits, es>> const& input,
					posit<nbits, es>& output,
					Window const& w, size_t* max_idx,
					size_t const input_idx, size_t const idx	){
	
	// Begin and end element to operate
	size_t const begin = w.window_idx[idx];
	size_t const end = w.window_idx[idx+1];

	// If there is no overlap between input and kernel
	if(begin == end)
		return;

	size_t input_i = input_idx;

	// Element only appears in 1 window
	if(begin+1 == end){
		input_i += w.map_window[begin];
	}
	// More than 1 element
	else{
		// Loop through elements to operate with input and kernel
		size_t max_i = *std::max_element(
							w.map_window.begin()+begin,
							w.map_window.begin()+end,
							[&](size_t a, size_t b){
								return input[input_idx+a] < input[input_idx+b];
						   	}
						);

		input_i += max_i;
	}

	output = input[input_i];

	if(max_idx != NULL)
		*max_idx = input_i;

	return;
}

#ifdef USING_LL_THREADS

template <unsigned nbits, unsigned es>
void maximumpool2d_thread(	StdTensor<posit<nbits, es>> const& input,
							StdTensor<posit<nbits, es>>& output,
							Window const* w, std::vector<size_t>* max_idx,
							size_t input_batch, size_t output_batch,
							size_t const n_samples	){

	bool const empty_max = (max_idx==NULL);

	// Get number of output channels
	size_t const input_channels = input.shape()[1];

	// Strides to loop tensors
	size_t const input_batch_stride = input.strides()[0];
	size_t const input_channel_stride = input.strides()[1];
	size_t const output_batch_stride = output.strides()[0];
	size_t const output_channel_stride = output.strides()[1];

	size_t const size = output_channel_stride;

	// Loop through batch
	for(size_t i=0; i<n_samples; i++){
		size_t input_channel = input_batch;
		size_t output_channel = output_batch;
		
		// Loop through input channels
		for(size_t j=0; j<input_channels; j++){

			// Loop through output rows and cols
			for(size_t idx=0; idx<size; idx++){
				size_t output_idx = output_channel+idx;
				size_t* max_i = (empty_max) ? NULL : &((*max_idx)[output_idx]);

				// Compute maximum pooling for that block
				do_maxpool2d<nbits, es>(	input, output[output_idx],
													*w, max_i,
													input_channel, idx	);
			}
				
			input_channel += input_channel_stride;
			output_channel += output_channel_stride;
		}
				
		input_batch += input_batch_stride;
		output_batch += output_batch_stride;
	}
}

template <unsigned nbits, unsigned es>
StdTensor<posit<nbits, es>> maximumpool2d(	StdTensor<posit<nbits, es>> const& input,
											size_t const kernel_size,
											size_t const stride,
											size_t const padding,
											std::vector<size_t>* max_idx=NULL,
											Window* w=NULL){
	//
	// TODO: throw error if kernel and input have different in_channels
	// TODO: check other errors
	
	StdTensor<posit<nbits, es>> result;
	if(maximumpool2d_vectorized<nbits, es>(input, kernel_size, stride, padding, max_idx, w, result))
		return result;

	// Get windows
	bool empty = (w==NULL);

	if(empty)
		w = new Window();

	if(!w->initialized){
		w->output_to_input(	input.shape()[2], input.shape()[3],
							kernel_size, kernel_size,
							stride, padding	);
	}

	// Get batch size and # of input channels
	size_t const batch_size = input.shape()[0];
	size_t const input_channels = input.shape()[1];

	// Create tensor for output
	StdTensor<posit<nbits, es>> output({batch_size, input_channels, w->output_height, w->output_width});

	bool const empty_max = (max_idx==NULL);
	if(!empty_max)
		max_idx->resize(output.size());

	// Strides to loop tensors
	size_t const input_batch_stride = input.strides()[0];
	size_t const output_batch_stride = output.strides()[0];

	// Distribute threads (each thread will take care of the same # of samples)
	const size_t max_threads = (LL_THREADS<batch_size) ? LL_THREADS : batch_size;
	std::vector<std::thread> threads;
	threads.reserve(max_threads);

	// Calculate load for each thread
	size_t const n_samples = batch_size / max_threads;
	size_t const nthreads_more = batch_size % max_threads;

	// Strides to jump between threads' samples
	size_t const input_samples_stride = n_samples * input_batch_stride; 
	size_t const output_samples_stride = n_samples * output_batch_stride; 

	// Start at first sample
	size_t input_samples_begin = 0;
	size_t output_samples_begin = 0;

	for(size_t t=0; t<max_threads; t++){

		// Get number of samples for this thread
		size_t thread_samples = n_samples;
		if(t < nthreads_more)
			thread_samples++;

		threads.push_back(std::thread(maximumpool2d_thread<nbits, es>,
										std::cref(input), std::ref(output),
										w, max_idx,
										input_samples_begin, output_samples_begin,
										thread_samples	));
		
		// Go to next samples
		input_samples_begin += input_samples_stride;
		output_samples_begin += output_samples_stride;

		if(t < nthreads_more){
			input_samples_begin += input_batch_stride;
			output_samples_begin += output_batch_stride;
		}
	}
	
	for(std::thread& t : threads) {
		t.join();
	}	

	if(empty)
		delete w;

	return output;
}


#else

template <unsigned nbits, unsigned es>
StdTensor<posit<nbits, es>> maximumpool2d(	StdTensor<posit<nbits, es>> const& input,
											size_t const kernel_size,
											size_t const stride,
											size_t const padding,
											std::vector<size_t>* max_idx=NULL,
											Window* w=NULL){

	// TODO: throw error if kernel and input have different in_channels
	// TODO: check other errors

	StdTensor<posit<nbits, es>> result;
	if(maximumpool2d_vectorized<nbits, es>(input, kernel_size, stride, padding, max_idx, w, result))
		return result;

	bool const empty = (w==NULL);

	if(empty)
		w  = new Window();

	if(!w->initialized){
		w->output_to_input(	input.shape()[2], input.shape()[3],
							kernel_size, kernel_size,
							stride, padding	);
	}

	size_t const batch_size = input.shape()[0];
	size_t const input_channels = input.shape()[1];

	StdTensor<posit<nbits, es>> output({batch_size, input_channels, w->output_height, w->output_width});

	bool const empty_max = (max_idx==NULL);
	if(!empty_max)
		max_idx->resize(output.size());

	size_t const input_batch_stride = input.strides()[0];
	size_t const input_channel_stride = input.strides()[1];
	size_t const output_batch_stride = output.strides()[0];
	size_t const output_channel_stride = output.strides()[1];

	size_t const size = output_channel_stride;

	size_t input_batch = 0;
	size_t output_batch = 0;

	// Loop through batch
	for(size_t i=0; i<batch_size; i++){
		size_t input_channel = input_batch;
		size_t output_channel = output_batch;

		// Loop through input channels
		for(size_t j=0; j<input_channels; j++){

			// Loop through output rows and cols
			for(size_t idx=0; idx<size; idx++){
				size_t output_idx = output_channel+idx;
				size_t* max_i = (empty_max) ? NULL : &((*max_idx)[output_idx]);

				// Compute maximum pooling for that block
				do_maxpool2d<nbits, es>(	input, output[output_idx],
													*w, max_i,
													input_channel, idx	);
			}
				
			input_channel += input_channel_stride;
			output_channel += output_channel_stride;
		}

		input_batch += input_batch_stride;
		output_batch += output_batch_stride;
	}

	if(empty)
		delete w;

	return output;
}

#endif /* USING_LL_THREADS */

template <unsigned nbits, unsigned es>
void do_maxpool2d_backward(	StdTensor<posit<nbits, es>> const& deltaN,
							StdTensor<posit<nbits, es>>& deltaN_1, 
							size_t const deltaN_channel,
							size_t const size, std::vector<size_t> const& max_idx	){
	
	std::unordered_map<size_t, std::vector<size_t>> map_input_output;

	for(size_t i=deltaN_channel, iend=deltaN_channel+size; i<iend; i++) {
		size_t const idx = max_idx[i];

		// If first time that input element is used in maxpool (appears in output)
		if(map_input_output.find(idx) == map_input_output.end())
			map_input_output.emplace(idx, std::vector<size_t>());

		map_input_output[idx].push_back(i); 
	}

	// Initialize Quire
	Quire<nbits, es> q;

	// Iterate hash map and do backward of maxpool
	for (std::pair<size_t, std::vector<size_t>> const& element : map_input_output) {
		switch(element.second.size()) {
			// Is not max in any window/deltaN entry
			case 0:
				break;

			// If only was max once
			case 1:
				deltaN_1[element.first] = deltaN[element.second[0]];
				break;
				
			// Was max in two output entries
			case 2:
				deltaN_1[element.first] = deltaN[element.second[0]] + deltaN[element.second[1]];
				break;

			// Was max in multiple sobrepositions, that is, appears more than once in output
			default:
				// Reset Quire
				q.clear();

				// Loop through elements to sum
				for(size_t const& idx : element.second){
					q += deltaN[idx]; 
				}

				deltaN_1[element.first] = to_posit(q);
				break;

		}
	}

	return;
}
					
#ifdef USING_LL_THREADS

template <unsigned nbits, unsigned es>
void maximumpool2d_backward_thread1(	StdTensor<posit<nbits, es>> const& deltaN,
										StdTensor<posit<nbits, es>>& deltaN_1,
										std::vector<size_t> const& max_idx,
										size_t const begin, size_t const n	){
	
	for(size_t i=begin, end=begin+n; i<end; i++) {
		deltaN_1[max_idx[i]] = deltaN[i];
	}
	
	return;
}

template <unsigned nbits, unsigned es>
void maximumpool2d_backward_thread2(	StdTensor<posit<nbits, es>> const& deltaN,
										StdTensor<posit<nbits, es>>& deltaN_1,
										std::vector<size_t> const& max_idx,
										size_t const begin_sample, size_t const n_samples	){
	
	// Strides to loop tensors
	size_t const deltaN_channel_stride = deltaN.strides()[1];
	
	// Number of elements of deltaN matrix (size of channel)
	size_t const size = deltaN_channel_stride;

	size_t deltaN_channel = begin_sample * deltaN_channel_stride;

	// Loop through matrices
	for(size_t i=0; i<n_samples; i++) {
		// Compute max pooling backpropagation for that image
		do_maxpool2d_backward(	deltaN, deltaN_1,
								deltaN_channel,
								size, max_idx	);

		deltaN_channel += deltaN_channel_stride;
	}
	
	return;
}

template <unsigned nbits, unsigned es>
StdTensor<posit<nbits, es>> maximumpool2d_backward(	StdTensor<posit<nbits, es>> const& deltaN,
													std::vector<size_t> const& input_shape,
													size_t const kernel_size, size_t const stride,
													std::vector<size_t> const& max_idx	){

	// Without overlap between windows, every element of the input is the maximum of one window at most
	if(kernel_size <= stride) {
		StdTensor<posit<nbits, es>> deltaN_1(input_shape);
		parallel_blocks(max_idx.size(), arrays::block, 64, [&](size_t const begin, size_t const end){
			for(size_t i=begin; i<end; i++)
				deltaN_1[max_idx[i]] = deltaN[i];
		});
		return deltaN_1;
	}

	// If we know there is no overlap between windows, 1st algorthm, else, 2nd algorithm
	bool const first = (kernel_size <= stride);
	void (*thread_function)(StdTensor<posit<nbits, es>> const&,
							StdTensor<posit<nbits, es>>&,
							std::vector<size_t> const&,
							size_t const, size_t const) = (first) ?
								maximumpool2d_backward_thread1<nbits, es> :
								maximumpool2d_backward_thread2<nbits, es>;

	StdTensor<posit<nbits, es>> deltaN_1(input_shape);
	
	// 1st algorithm divides output tensor by entries
	// 2nd algorithm divides output tensor by images/channels
	size_t const size = (first) ? 
							max_idx.size() :
							deltaN_1.shape()[0]*deltaN_1.shape()[1];
	
	// Declare threads (each thread will take care of the same # of samples)
	std::vector<std::thread> threads;
	size_t const max_threads = (LL_THREADS<size) ? LL_THREADS : size;
	threads.reserve(max_threads);
	
	// Calculate load for each thread
	size_t const n_samples = size / max_threads;
	size_t const nthreads_more = size % max_threads;

	// Start at first sample
	size_t begin = 0;

	for(size_t t=0; t<max_threads; t++) {
		// Get number of samples for this thread
		size_t const thread_samples = (t<nthreads_more) ? n_samples+1 : n_samples;

		threads.push_back(std::thread(thread_function,
										std::cref(deltaN), std::ref(deltaN_1),
										std::cref(max_idx),
										begin, thread_samples	));

		// Go to next samples
		begin += thread_samples;
	}	

	for(std::thread& t : threads) {
		t.join();
	}	

	return deltaN_1;
}

#else

template <unsigned nbits, unsigned es>
StdTensor<posit<nbits, es>> maximumpool2d_backward(	StdTensor<posit<nbits, es>> const& deltaN,
													std::vector<size_t> const& input_shape,
													size_t const kernel_size, size_t const stride,
													std::vector<size_t> const& max_idx	){

	StdTensor<posit<nbits, es>> deltaN_1(input_shape);

	if(stride >= kernel_size) {
		for(size_t i=0, size=max_idx.size(); i<size; i++) {
			deltaN_1[max_idx[i]] = deltaN[i];
		}
	}
	else {
		// Strides to loop tensors
		size_t const deltaN_channel_stride = deltaN.strides()[1];
		
		// Number of channels (matrices) of input/output
		size_t const total_channels = deltaN_1.shape()[0]*deltaN_1.shape()[1];
		// Number of elements of deltaN matrix (size of channel)
		size_t const size = deltaN_channel_stride;

		size_t deltaN_channel = 0;

		// Loop through matrices
		for(size_t i=0; i<total_channels; i++) {
			// Compute max pooling backpropagation for that image
			do_maxpool2d_backward(	deltaN, deltaN_1,
									deltaN_channel,
									size, max_idx	);

			deltaN_channel += deltaN_channel_stride;
		}
	}	

	return deltaN_1;
}

#endif /* USING_LL_THREADS */

#endif /* MAXIMUMPOOL_HPP */
