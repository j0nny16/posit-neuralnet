#ifndef ROUNDED_LAYERS_HPP
#define ROUNDED_LAYERS_HPP

// The layers of PositNN for float32, with operands rounded to other formats. A network that is a template over the
// types of PositNN takes them as soon as all of its types are float.
//
// As in the papers on MX and NVFP4, only what goes into matrix products and convolutions is rounded: weights and
// activations in the forward pass, weights, activations and gradients in the backward pass. Sums, biases, activation
// functions, the loss, the optimizer and the weights it keeps are float32. The blocks run in the direction of the sums:
//   forward                    activations and weights along the inputs of the layer
//   gradient of the input      gradients and weights along the outputs of the layer
//   gradient of the weight     gradients and activations along the images of the batch
//
// As in the other layers, the gradient that comes in belongs to the loss of single images. The mean over the batch is
// taken here, for all layers

// General headers
#include <cmath>
#include <random>
#include <stdexcept>
#include <vector>

// Custom headers
#include "formats.hpp"
#include "matrix.hpp"
#include "../activation/ReLU.hpp"
#include "../activation/Sigmoid.hpp"
#include "../layer/BatchNorm2d.hpp"
#include "../layer/Conv2d.hpp"
#include "../layer/Dropout.hpp"
#include "../layer/Layer.hpp"
#include "../layer/Linear.hpp"
#include "../layer/MaxPool2d.hpp"
#include "../layer/Transposed_Conv2d.hpp"
#include "../optimizer/Adam.hpp"

namespace rounded {

// What a network rounds. Layers take the scheme that is current when they are made
struct Scheme {
	Format weight, activation, gradient;
	bool random_gradients = false;			// round gradients up or down at random
	bool exact_ends = false;				// the first and the last layer are not rounded
	bool forward_only = false;				// the backward pass is not rounded
	uint64_t seed = 1;

	size_t layers = 0;						// made so far
	uint64_t draws = 0;
	Count weights, activations, gradients;	// what was rounded

	bool rounds(size_t const layer) const { return !(exact_ends && (layer==0 || layer+1==layers)); }

	enum class Role { weight, activation, gradient };

	// x[outer][n][inner], with blocks along n. Returns x itself if there is nothing to do
	float const* round(size_t const layer, Role const role, bool const forward, size_t const outer, size_t const n, size_t const inner,
			float const* x, std::vector<float>& space) {
		static Format const exact;
		bool const off = !rounds(layer) || (forward_only && !forward);
		Format const& f = off ? exact : (role==Role::weight) ? weight : (role==Role::activation) ? activation : gradient;
		Count& count = (role==Role::weight) ? weights : (role==Role::activation) ? activations : gradients;
		size_t const size = outer*n*inner;
		if(f.exact()) {
			count.add(f, size, 0);
			return x;
		}
		space.resize(size);
		uint64_t const key = (role==Role::gradient && random_gradients) ? seed*1000003 + ++draws : 0;
		rounded::round(f, outer, n, inner, x, space.data(), key, &count);
		return space.data();
	}
};

inline std::shared_ptr<Scheme>& current_scheme() {
	static std::shared_ptr<Scheme> scheme = std::make_shared<Scheme>();
	return scheme;
}

using Role = Scheme::Role;

// What the layers with weights have in common
class WeightedLayer : public Layer<float> {
protected:
	// biased=false: the weight alone, as before a batch normalization
	WeightedLayer(std::vector<size_t> const& shape, size_t const outputs, bool const biased=true) :
		weight(shape), bias(biased ? outputs : 0), weight_gradient(shape), bias_gradient(biased ? outputs : 0), scheme(current_scheme()), number(scheme->layers++)
	{
		this->register_parameter(weight, weight_gradient);
		if(biased)
			this->register_parameter(bias, bias_gradient);
		kaiming_uniform<float, float>(weight, std::sqrt(5.0f));
		float const bound = 1 / std::sqrt(calculate_correct_fan<float, float>(weight, Mode::fan_in));
		set_uniform<float, float>(bias, -bound, bound);
	}

	float const* round(Role const role, bool const forward, size_t const outer, size_t const n, size_t const inner, float const* x, std::vector<float>& space) {
		return scheme->round(number, role, forward, outer, n, inner, x, space);
	}

	void expect_forward(size_t const batch) const {
		if(input.empty() || input.shape()[0]!=batch)
			throw std::runtime_error("[rounded] backward() does not fit to the last forward()");
	}

	void add_weight_gradient(std::vector<float> const& sum, size_t const batch) {
		for(size_t i=0; i<sum.size(); i++)
			weight_gradient[i] += sum[i] / float(batch);
	}

	// delta: [batch][outputs][places]
	void add_bias_gradient(StdTensor<float> const& delta) {
		if(bias_gradient.empty())
			return;
		size_t const batch = delta.shape()[0], outputs = delta.shape()[1], places = delta.size() / (batch*outputs);
		for(size_t o=0; o<outputs; o++) {
			double sum = 0;
			for(size_t b=0; b<batch; b++)
				for(size_t p=0; p<places; p++)
					sum += double(delta[(b*outputs+o)*places+p]);
			bias_gradient[o] += float(sum / double(batch));
		}
	}

	void add_bias(StdTensor<float>& y) const {
		if(bias.empty())
			return;
		size_t const batch = y.shape()[0], outputs = y.shape()[1], places = y.size() / (batch*outputs);
		parallel_for(batch, [&](size_t const b) {
			for(size_t o=0; o<outputs; o++)
				for(size_t p=0; p<places; p++)
					y[(b*outputs+o)*places+p] += bias[o];
		});
	}

	StdTensor<float> weight, bias, weight_gradient, bias_gradient, input;
	std::shared_ptr<Scheme> scheme;
	size_t number;
	std::vector<float> space1, space2;
};

} // namespace rounded

template <>
class Linear<float, float, float, float> : public rounded::WeightedLayer {
public:
	Linear(size_t const _in, size_t const _out) : WeightedLayer({_out, _in}, _out), in(_in), out(_out) { }

	StdTensor<float> forward(StdTensor<float> const& x) {
		input = x;
		size_t const batch = x.shape()[0];
		float const* const a = round(rounded::Role::activation, true, batch, in, 1, x.data(), space1);
		float const* const w = round(rounded::Role::weight, true, out, in, 1, weight.data(), space2);
		std::vector<float> turned(in*out);
		rounded::transpose(out, in, w, turned.data());
		StdTensor<float> y({batch, out});
		rounded::multiply_add(batch, in, out, a, turned.data(), y.data());
		add_bias(y);
		return y;
	}

	StdTensor<float> backward(StdTensor<float> const& delta) {
		size_t const batch = delta.shape()[0];
		expect_forward(batch);
		{
			float const* const d = round(rounded::Role::gradient, false, 1, batch, out, delta.data(), space1);
			float const* const a = round(rounded::Role::activation, false, 1, batch, in, input.data(), space2);
			std::vector<float> turned(batch*out), sum(in*out);
			rounded::transpose(batch, out, d, turned.data());
			rounded::multiply_add(out, batch, in, turned.data(), a, sum.data());
			add_weight_gradient(sum, batch);
			add_bias_gradient(delta);
		}
		float const* const d = round(rounded::Role::gradient, false, batch, out, 1, delta.data(), space1);
		float const* const w = round(rounded::Role::weight, false, 1, out, in, weight.data(), space2);
		StdTensor<float> below({batch, in});
		rounded::multiply_add(batch, out, in, d, w, below.data());
		return below;
	}

private:
	size_t in, out;
};

template <>
class Conv2d<float, float, float, float> : public rounded::WeightedLayer {
public:
	Conv2d(size_t const _in, size_t const _out, size_t const _kernel, size_t const _stride=1, size_t const _padding=0, size_t const dilation=1, bool const biased=true) :
		WeightedLayer({_out, _in, _kernel, _kernel}, _out, biased), in(_in), out(_out), kernel(_kernel), stride(_stride), padding(_padding)
	{
		if(dilation!=1)
			throw std::invalid_argument("[Conv2d<float>] no dilation");
	}

	StdTensor<float> forward(StdTensor<float> const& x) {
		input = x;
		g = {x.shape()[0], in, out, x.shape()[2], x.shape()[3], kernel, stride, padding};
		float const* const a = round(rounded::Role::activation, true, g.batch, in, g.height*g.width, x.data(), space1);
		float const* const w = round(rounded::Role::weight, true, out, in, kernel*kernel, weight.data(), space2);
		std::vector<float> turned(weight.size());
		rounded::transpose(out, g.patch(), w, turned.data());
		StdTensor<float> y({g.batch, out, g.rows(), g.columns()});
		rounded::to_small(g, a, turned.data(), y.data());
		add_bias(y);
		return y;
	}

	StdTensor<float> backward(StdTensor<float> const& delta) {
		expect_forward(delta.shape()[0]);
		{
			float const* const d = round(rounded::Role::gradient, false, 1, g.batch, out*g.places(), delta.data(), space1);
			float const* const a = round(rounded::Role::activation, false, 1, g.batch, in*g.height*g.width, input.data(), space2);
			std::vector<float> sum(weight.size());
			rounded::to_weight(g, d, a, sum.data());
			add_weight_gradient(sum, g.batch);
			add_bias_gradient(delta);
		}
		float const* const d = round(rounded::Role::gradient, false, g.batch, out, g.places(), delta.data(), space1);
		float const* const w = round(rounded::Role::weight, false, 1, out, g.patch(), weight.data(), space2);
		StdTensor<float> below(input.shape());
		rounded::to_large(g, d, w, below.data());
		return below;
	}

private:
	size_t in, out, kernel, stride, padding;
	rounded::Geometry g{};
};

template <>
class TransposedConv2d<float, float, float, float> : public rounded::WeightedLayer {
public:
	TransposedConv2d(size_t const _in, size_t const _out, size_t const _kernel, size_t const _stride=1, size_t const _padding=0, size_t const _output_padding=0, size_t const dilation=1) :
		WeightedLayer({_in, _out, _kernel, _kernel}, _out), in(_in), out(_out), kernel(_kernel), stride(_stride), padding(_padding), output_padding(_output_padding)
	{
		if(dilation!=1)
			throw std::invalid_argument("[TransposedConv2d<float>] no dilation");
	}

	StdTensor<float> forward(StdTensor<float> const& x) {
		input = x;
		auto const size = [&](size_t const n) { return (n-1)*stride + kernel + output_padding - 2*padding; };
		g = {x.shape()[0], out, in, size(x.shape()[2]), size(x.shape()[3]), kernel, stride, padding};
		float const* const a = round(rounded::Role::activation, true, g.batch, in, g.places(), x.data(), space1);
		float const* const w = round(rounded::Role::weight, true, 1, in, g.patch(), weight.data(), space2);
		StdTensor<float> y({g.batch, out, g.height, g.width});
		rounded::to_large(g, a, w, y.data());
		add_bias(y);
		return y;
	}

	StdTensor<float> backward(StdTensor<float> const& delta) {
		expect_forward(delta.shape()[0]);
		{
			float const* const d = round(rounded::Role::gradient, false, 1, g.batch, out*g.height*g.width, delta.data(), space1);
			float const* const a = round(rounded::Role::activation, false, 1, g.batch, in*g.places(), input.data(), space2);
			std::vector<float> sum(weight.size());
			rounded::to_weight(g, a, d, sum.data());
			add_weight_gradient(sum, g.batch);
			add_bias_gradient(delta);
		}
		float const* const d = round(rounded::Role::gradient, false, g.batch, out, g.height*g.width, delta.data(), space1);
		float const* const w = round(rounded::Role::weight, false, in, out, kernel*kernel, weight.data(), space2);
		std::vector<float> turned(weight.size());
		rounded::transpose(in, g.patch(), w, turned.data());
		StdTensor<float> below(input.shape());
		rounded::to_small(g, d, turned.data(), below.data());
		return below;
	}

private:
	size_t in, out, kernel, stride, padding, output_padding;
	rounded::Geometry g{};
};

namespace arrays {

template <>
inline void rectify<float>(size_t const n, float* x, unsigned char* zero) {
	parallel_blocks(n, 4*block, 64, [&](size_t const begin, size_t const end) {
		for(size_t i=begin; i<end; i++) {
			zero[i] = (x[i]<=0);			// NaN stays
			x[i] = (x[i]<=0) ? 0.0f : x[i];
		}
	});
}

template <>
inline void clear_where<float>(size_t const n, float* x, unsigned char const* zero) {
	parallel_blocks(n, 4*block, 64, [&](size_t const begin, size_t const end) {
		for(size_t i=begin; i<end; i++)
			x[i] = zero[i] ? 0.0f : x[i];
	});
}

} // namespace arrays

// Batch normalization in float32, as in LibTorch, with the sums in double. Nothing here is rounded
template <>
class BatchNorm2d<float, float, float, float> : public Layer<float> {
public:
	BatchNorm2d(size_t const _features, double const _eps=1e-5, double const _momentum=0.1) :
		features(_features), eps(_eps), momentum(_momentum), gamma(_features), beta(_features), gamma_gradient(_features), beta_gradient(_features),
		running_mean(_features, 0.0), running_variance(_features, 1.0), stddev(_features)
	{
		this->register_parameter(gamma, gamma_gradient);
		this->register_parameter(beta, beta_gradient);
		gamma.set(1.0f);
		beta.set(0.0f);
	}

	StdTensor<float> forward(StdTensor<float> const& x) {
		if(x.dim()!=4 || x.shape()[1]!=features)
			throw std::invalid_argument("[BatchNorm2d<float>] expects [N, C, H, W] with C features");
		batch = x.shape()[0];
		places = x.shape()[2]*x.shape()[3];
		size_t const M = batch*places;
		StdTensor<float> y(x.shape());
		bool const learns = Layer<float>::training;
		x_norm = learns ? StdTensor<float>(x.shape()) : StdTensor<float>();
		parallel_for(features, [&](size_t const c) {
			double mean = running_mean[c], variance = running_variance[c];
			if(learns) {
				double sum = 0, squares = 0;
				for(size_t b=0; b<batch; b++)
					for(size_t p=0; p<places; p++)
						sum += double(x[(b*features+c)*places+p]);
				mean = sum / double(M);
				for(size_t b=0; b<batch; b++)
					for(size_t p=0; p<places; p++) {
						double const d = double(x[(b*features+c)*places+p]) - mean;
						squares += d*d;
					}
				variance = squares / double(M);
				running_mean[c] = (1-momentum)*running_mean[c] + momentum*mean;
				running_variance[c] = (1-momentum)*running_variance[c] + momentum*variance*double(M)/double(M>1 ? M-1 : 1);
			}
			double const s = std::sqrt(variance + eps);
			if(learns)
				stddev[c] = s;
			for(size_t b=0; b<batch; b++)
				for(size_t p=0; p<places; p++) {
					size_t const i = (b*features+c)*places+p;
					float const n = float((double(x[i]) - mean) / s);
					if(learns)
						x_norm[i] = n;
					y[i] = n*gamma[c] + beta[c];
				}
		});
		return y;
	}

	StdTensor<float> backward(StdTensor<float> const& delta) {
		if(x_norm.empty() || delta.shape()!=x_norm.shape())
			throw std::runtime_error("[BatchNorm2d<float>] backward() does not fit to the last forward() in training mode");
		size_t const M = batch*places;
		StdTensor<float> dx(delta.shape());
		parallel_for(features, [&](size_t const c) {
			double sum = 0, sum_norm = 0;
			for(size_t b=0; b<batch; b++)
				for(size_t p=0; p<places; p++) {
					size_t const i = (b*features+c)*places+p;
					sum += double(delta[i]);
					sum_norm += double(delta[i])*double(x_norm[i]);
				}
			// the gradients of the parameters are means over the batch, as in the other layers
			gamma_gradient[c] += float(sum_norm / double(batch));
			beta_gradient[c] += float(sum / double(batch));
			double const factor = double(gamma[c]) / (double(M)*stddev[c]);
			for(size_t b=0; b<batch; b++)
				for(size_t p=0; p<places; p++) {
					size_t const i = (b*features+c)*places+p;
					dx[i] = float(factor * (double(M)*double(delta[i]) - sum - double(x_norm[i])*sum_norm));
				}
		});
		return dx;
	}

	std::vector<double> const& get_running_mean() const { return running_mean; }
	std::vector<double> const& get_running_variance() const { return running_variance; }

private:
	size_t features;
	double eps, momentum;
	StdTensor<float> gamma, beta, gamma_gradient, beta_gradient, x_norm;
	std::vector<double> running_mean, running_variance, stddev;
	size_t batch = 0, places = 0;
};

template <>
class Sigmoid<float, float> {
public:
	StdTensor<float> forward(StdTensor<float> const& x) {
		output = x;
		parallel_blocks(x.size(), 4096, 64, [&](size_t const begin, size_t const end) {
			for(size_t i=begin; i<end; i++)
				output[i] = 1 / (1 + std::exp(-x[i]));
		});
		return output;
	}

	StdTensor<float> backward(StdTensor<float> delta) const {
		for(size_t i=0; i<delta.size(); i++)
			delta[i] *= output[i] * (1-output[i]);
		return delta;
	}

private:
	StdTensor<float> output;
};

// Without padding. The first of several equal numbers is the largest, as in the other version
template <>
class MaxPool2d<float, float> {
public:
	MaxPool2d(size_t const _kernel, size_t const _stride=0, size_t const padding=0) : kernel(_kernel), stride(_stride==0 ? _kernel : _stride) {
		if(padding!=0)
			throw std::invalid_argument("[MaxPool2d<float>] no padding");
	}

	StdTensor<float> forward(StdTensor<float> const& x) {
		shape = x.shape();
		size_t const maps = shape[0]*shape[1], height = shape[2], width = shape[3];
		size_t const h = (height-kernel)/stride + 1, w = (width-kernel)/stride + 1;
		StdTensor<float> y({shape[0], shape[1], h, w});
		largest.resize(y.size());
		parallel_blocks(maps, 32, 1, [&](size_t const begin, size_t const end) {
			for(size_t m=begin; m<end; m++)
				for(size_t r=0; r<h; r++)
					for(size_t c=0; c<w; c++) {
						size_t best = (m*height + r*stride)*width + c*stride;
						for(size_t i=0; i<kernel; i++)
							for(size_t j=0; j<kernel; j++) {
								size_t const at = (m*height + r*stride+i)*width + c*stride+j;
								if(x[at]>x[best] || x[at]!=x[at])
									best = at;
							}
						largest[(m*h+r)*w+c] = best;
						y[(m*h+r)*w+c] = x[best];
					}
		});
		return y;
	}

	StdTensor<float> backward(StdTensor<float> const& delta) const {
		StdTensor<float> below(shape);
		for(size_t i=0; i<delta.size(); i++)
			below[largest[i]] += delta[i];
		return below;
	}

private:
	size_t kernel, stride;
	std::vector<size_t> shape, largest;
};

// Draws the same zeros as the other version
template <>
class Dropout<float> : public Layer<float> {
public:
	Dropout(float const _p=0.5) : p(_p) { }

	void seed(std::minstd_rand0::result_type const value) {
		generator.seed(value);
	}

	StdTensor<float> forward(StdTensor<float> const& x) {
		if(!this->training)
			return x;
		zero.resize(x.size());
		for(unsigned char& z : zero)
			z = dropped(generator, p);
		return dropout(x);
	}

	StdTensor<float> backward(StdTensor<float> const& x) const {
		if(x.size()!=zero.size())
			throw std::runtime_error("[Dropout<float>] backward() does not fit to the last forward()");
		return dropout(x);
	}

private:
	StdTensor<float> dropout(StdTensor<float> x) const {
		float const scale = 1/(1-p);
		for(size_t i=0; i<x.size(); i++)
			x[i] = zero[i] ? 0.0f : x[i]*scale;
		return x;
	}

	float p;
	std::minstd_rand0 generator;
	std::vector<unsigned char> zero;
};

// The formulas of torch.optim.Adam
template <>
class Adam<float> : public Optimizer<float> {
public:
	Adam(std::vector<Parameter<float>> parameters, AdamOptions<float> const _options) : Optimizer<float>(parameters), _options(_options) {
		for(Parameter<float> const& p : this->_parameters) {
			m.push_back(StdTensor<float>(p.weight.shape()));
			v.push_back(StdTensor<float>(p.weight.shape()));
		}
	}

	AdamOptions<float>& options() { return _options; }

	void step(double const loss_scale=1) {
		_options.t++;
		Optimizer<float>::step(loss_scale);
	}

private:
	void update_parameter(Parameter<float>& p, size_t const i, double const loss_scale) override {
		float const b1 = float(_options.beta_1), b2 = float(_options.beta_2), eps = float(_options.eps), unscale = float(1/loss_scale);
		float const size = float(_options.learning_rate / (1-std::pow(_options.beta_1, double(_options.t))));
		float const root = float(1/std::sqrt(1-std::pow(_options.beta_2, double(_options.t))));
		float *const w = p.weight.data(), *const mean = m[i].data(), *const square = v[i].data();
		float const* const gradient = p.gradient.data();
		parallel_blocks(p.weight.size(), 16384, 64, [&](size_t const begin, size_t const end) {
			for(size_t j=begin; j<end; j++) {
				float const g = gradient[j]*unscale;
				mean[j] = b1*mean[j] + (1-b1)*g;
				square[j] = b2*square[j] + (1-b2)*g*g;
				w[j] -= size*mean[j] / (std::sqrt(square[j])*root + eps);
			}
		});
	}

	AdamOptions<float> _options;
	std::vector<StdTensor<float>> m, v;
};

#endif /* ROUNDED_LAYERS_HPP */
