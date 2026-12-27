#ifndef TRAIN_TEST_THREADS_HPP
#define TRAIN_TEST_THREADS_HPP

#ifdef HL_THREADS
	#if HL_THREADS>1
		#define USING_HL_THREADS
	#endif
#endif /* HL_THREADS */

// General headers
#include <algorithm>
#include <numeric>
#include <thread>
#include <universal/number/posit/posit.hpp>

// Custom headers
#include "../tensor/StdTensor.hpp"
#include "Quire.hpp"

template <typename Loss, typename T, template<typename> class Model, typename Target>
void batch_worker(	Model<T>& master_model,
					StdTensor<typename T::Forward> const& batch_data,
					StdTensor<Target> const& batch_target,
					size_t const batch_begin, size_t const batch_end,
					std::vector<StdTensor<typename T::Optimizer>>& gradients,
					float& loss_value	){

	// Local model
	Model<T> model;
	model.train();
	
	// Copy master parameters
	copy_parameters(master_model.parameters(), model.parameters());

	// Slice batch
	StdTensor<typename T::Forward> data = batch_data.slice(batch_begin, batch_end);
	StdTensor<Target> target = batch_target.slice(batch_begin, batch_end);

	// Forward pass
	auto output = model.forward(data);
	auto loss = Loss(output, target, Reduction::Sum);

	// Update loss of master
	loss_value = loss.template item<float>();

	// Backward pass and optimize
	model.zero_grad();
	loss.backward(model);

	// Copy gradients
	std::vector<Parameter<typename T::Optimizer>>& model_parameters = model.parameters();
	size_t nparameters = model_parameters.size();
	gradients.reserve(nparameters);

	for(size_t i=0; i<nparameters; i++){
		gradients.push_back(model_parameters[i].gradient);
	}
}

template <typename Loss, typename T, template<typename> class Model, typename Target>
void forward_backward(	Model<T>& model,
						StdTensor<typename T::Forward> data,
						StdTensor<Target> target,
						std::vector<float>& losses,
						std::vector<std::vector<StdTensor<typename T::Optimizer>>>& gradients){
	
	// Batch size
	size_t const batch_size = target.shape()[0];

	// Batch threads
	size_t const batch_workers = (HL_THREADS<batch_size) ? HL_THREADS : batch_size;
	std::vector<std::thread> workers_threads;
	workers_threads.reserve(batch_workers);
	 
	// Related variables
	losses.resize(batch_workers);
	gradients.resize(batch_workers);
	
	// Distribute load (slice batch)
	size_t const worker_samples = batch_size / batch_workers;
	size_t const overloaded_workers = batch_size % batch_workers;

	size_t batch_begin, batch_end=0;

	// Initialize batch threads
	for(size_t t=0; t<batch_workers; t++){
		batch_begin = batch_end;

		size_t const nsamples = (t < overloaded_workers) ?
									worker_samples+1 : worker_samples;

		batch_end += nsamples;

		workers_threads.push_back(std::thread(batch_worker<Loss, T, Model, Target>,
										std::ref(model),
										std::cref(data), std::cref(target),
										batch_begin, batch_end,
										std::ref(gradients[t]),
										std::ref(losses[t])));
	}

	for(std::thread& t : workers_threads)
		t.join();

	return;
}

// Adds the exact product of a gradient and a number of samples. The number may need more digits than a small
// posit has, its powers of 2 do not
template <typename Sum, unsigned nbits, unsigned es>
inline void add_samples(Sum& q, posit<nbits, es> const& gradient, size_t samples) {
	for(double power=1; samples>0; samples>>=1, power*=2){
		if(samples & 1)
			q += Quire_mul(gradient, posit<nbits, es>(power));
	}
}

// batch_size: see sum_gradients
template <unsigned nbits, unsigned es>
void gradient_worker(	std::vector<Parameter<posit<nbits, es>>>& model_parameters,
						std::vector<std::vector<StdTensor<posit<nbits, es>>>> const& gradients,
						size_t const elem_begin, size_t const nelem, size_t const batch_size=0){
	
	size_t const ngradients = gradients.size();
	size_t const worker_samples = batch_size / ngradients;
	size_t const overloaded_workers = batch_size % ngradients;

	size_t n = elem_begin;
	size_t counter = 0;
	posit<nbits, es> aux;
	Quire<nbits, es> q;

	for(size_t i=0, size=model_parameters.size(); i<size && counter<nelem; i++){
		size_t parameter_size = model_parameters[i].gradient.size();

		while(n<parameter_size && counter<nelem){
			q.clear();

			// Every gradient is a mean over the samples of its worker
			for(size_t t=0; t<ngradients; t++){
				if(overloaded_workers == 0)
					q += gradients[t][i][n];
				else
					add_samples(q, gradients[t][i][n], (t < overloaded_workers) ? worker_samples+1 : worker_samples);
			}

			aux = to_posit(q);
			aux /= (overloaded_workers == 0) ? ngradients : batch_size;

			// Like the layers, which add to the gradient until zero_grad()
			model_parameters[i].gradient[n] += aux;
			
			n++;
			counter++;
		}

		n -= parameter_size;
	}
	
	return;
}

// Adds the mean over the batch to the gradients of the model, from those that forward_backward() returned. With the
// number of samples of the batch, workers that had one sample more than others count accordingly. Without it, all
// count the same, which is right if HL_THREADS divides the batch
template <unsigned nbits, unsigned es>
void sum_gradients(	std::vector<Parameter<posit<nbits, es>>>& model_parameters,
					std::vector<std::vector<StdTensor<posit<nbits, es>>>> const& gradients,
					size_t const batch_size=0	){

	// Total number of elements to sum of parameters
	size_t const nelem = std::accumulate(model_parameters.begin(), model_parameters.end(), size_t(0),
		[](size_t sum, Parameter<posit<nbits, es>> const& parameter){ return sum + parameter.gradient.size(); });

	if(nelem==0 || gradients.empty())
		return;

	// Gradient threads
	size_t const gradient_workers = (HL_THREADS<nelem) ? HL_THREADS : nelem;
	std::vector<std::thread> workers_threads;
	workers_threads.reserve(gradient_workers);
	 
	// Distribute load (distribute elements)
	size_t const worker_nelem = nelem / gradient_workers;
	size_t const overloaded_workers = nelem % gradient_workers;

	size_t elem_begin=0;

	// Initialize gradient threads
	for(size_t t=0; t<gradient_workers; t++){
		size_t const nelem = (t < overloaded_workers) ?
								worker_nelem+1 : worker_nelem;

		workers_threads.push_back(std::thread(gradient_worker<nbits, es>,
										std::ref(model_parameters), std::cref(gradients),
										elem_begin, nelem, batch_size));

		elem_begin += nelem;
	}

	for(std::thread& t : workers_threads)
		t.join();

	return;
}

template <typename Loss, typename T, template<typename> class Model, typename Target>
void forward_worker(	Model<T>& master_model,
						StdTensor<typename T::Forward> const& batch_data,
						StdTensor<Target> const& batch_target,
						StdTensor<Target>& pred,
						size_t const batch_begin, size_t const batch_end,
						float& loss_value	){

	// Local model
	Model<T> model;
	model.eval();
	
	// Copy master parameters
	copy_parameters(master_model.parameters(), model.parameters());

	// Slice batch
	StdTensor<typename T::Forward> data = batch_data.slice(batch_begin, batch_end);
	StdTensor<Target> target = batch_target.slice(batch_begin, batch_end);

	// Forward pass
	auto output = model.forward(data);
	auto loss = Loss(output, target, Reduction::Sum);

	// Update loss of master
	loss_value = loss.template item<float>();

	// Get prediction from output
	auto local_pred = output.template argmax<Target>(1);
	
	// Move to pred Tensor
	std::vector<Target> const& from = local_pred.vector();
	std::vector<Target>& to = pred.vector();
	size_t offset = batch_begin * pred.strides()[0];
	std::copy(from.begin(), from.end(), to.begin()+offset);
}

template <typename Loss, typename T, template<typename> class Model, typename Target>
StdTensor<Target> forward(	Model<T>& model,
							StdTensor<typename T::Forward> data,
							StdTensor<Target> target,
							std::vector<float>& losses	){
	
	// Batch size
	size_t const batch_size = target.shape()[0];

	// Batch threads
	size_t const batch_workers = (HL_THREADS<batch_size) ? HL_THREADS : batch_size;
	std::vector<std::thread> workers_threads;
	workers_threads.reserve(batch_workers);
	 
	// Related variables
	losses.resize(batch_workers);
	
	// Distribute load (slice batch)
	size_t const worker_samples = batch_size / batch_workers;
	size_t const overloaded_workers = batch_size % batch_workers;

	StdTensor<Target> pred(target.shape());
	size_t batch_begin, batch_end=0;

	// Initialize batch threads
	for(size_t t=0; t<batch_workers; t++){
		batch_begin = batch_end;

		size_t const nsamples = (t < overloaded_workers) ?
									worker_samples+1 : worker_samples;

		batch_end += nsamples;

		workers_threads.push_back(std::thread(forward_worker<Loss, T, Model, Target>,
										std::ref(model),
										std::cref(data), std::cref(target),
										std::ref(pred),
										batch_begin, batch_end,
										std::ref(losses[t])	));
	}

	for(std::thread& t : workers_threads)
		t.join();

	return pred;
}

#endif /* TRAIN_TEST_THREADS_HPP */
