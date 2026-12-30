#ifndef CONV2D_HPP
#define CONV2D_HPP

// General headers
#include <cmath>
#include <stdexcept>
#include <vector>

// Custom headers
#include "init.hpp"
#include "Layer.hpp"
#include "../tensor/convolution.hpp"
#include "../tensor/transposed_convolution.hpp"
#include "../tensor/MixedTensor.hpp"
#include "../tensor/sum.hpp"
#include "../tensor/StdTensor.hpp"

template <typename OptimizerT, typename ForwardT=OptimizerT, typename BackwardT=ForwardT, typename GradientT=BackwardT>
class Conv2d : public Layer<OptimizerT> {
// TODO: implement dilation
public:
	// bias=false: no bias, as before a batch normalization. The parameters are then the weight alone
	Conv2d(size_t _in_channels, size_t _out_channels, size_t _kernel_size, size_t _stride=1, size_t _padding=0, size_t _dilation=1, bool const _bias=true) :
		in_channels(_in_channels),
		out_channels(_out_channels),
		kernel_size(_kernel_size),
		stride(_stride),
		padding(_padding),
		dilation(_dilation),
		weight({out_channels, in_channels, kernel_size, kernel_size}),
		bias(_bias ? out_channels : 0),
		weight_gradient({out_channels, in_channels, kernel_size, kernel_size}),
		bias_gradient(_bias ? out_channels : 0)
	{
		this->register_parameter(weight, weight_gradient);
		if(_bias)
			this->register_parameter(bias, bias_gradient);

		reset_parameters();
	}

	// Same initialization as torch.nn.Conv2d, and the same shape as Linear's:
	// draw into the optimizer copy, which is the one the optimizer actually owns,
	// then let MixedTensor::update() derive the forward and backward copies. The
	// bounds are computed in float so that std::sqrt can be used.
	void reset_parameters() {
		kaiming_uniform<OptimizerT, float>(weight.get_optimizer(), std::sqrt(5));

		if (!bias.get_optimizer().empty()) {
			float fan_in = calculate_correct_fan<OptimizerT, float>(weight.get_optimizer(), Mode::fan_in);
			float bound = 1.0 / std::sqrt(fan_in);
			set_uniform<OptimizerT, float>(bias.get_optimizer(), -bound, bound);
		}

		weight.update();
		bias.update();
	}

	void scale_tensors(bool const on=true) override {
		Layer<OptimizerT>::scale_tensors(on);
		weight.scale_tensors(on);
		bias.scale_tensors(on);
	}

	template <typename T>
	StdTensor<ForwardT> forward(StdTensor<T> const& x) {
		if(this->scaling)
			return forward_scaled(scale::normalized<ForwardT>(x));

		input = x;
		saved_input_shape = input.shape();
		return convolution2d<ForwardT::nbits, ForwardT::es>(x, weight.get_forward(), bias.get_forward(), stride, padding, 1, dilation, &w1);
	}

	template <typename T>
	StdTensor<BackwardT> backward(StdTensor<T> const& delta) {
		// With scales the gradient may come from a wider type without one, for example from Sigmoid
		StdTensor<BackwardT> rounded;
		if(this->scaling) {
			rounded = scale::normalized<BackwardT>(delta);
			gradient(rounded);
		}
		else
			gradient(delta);

		// The gradient w.r.t. the input of a convolution is a transposed convolution
		// of delta with the same weight, so no manual weight rotation is needed.
		//
		// Fix: the previous convolution2d + rotate_weight path zero-padded the border
		// rows that the forward floor division drops when stride > 1, even though those
		// input positions do contribute to an output. That zeroed real gradient and
		// corrupted the gradients of all preceding layers. output_padding recovers the
		// dropped rows and reproduces the original input size exactly.
		if (saved_input_shape.empty())
			throw std::runtime_error("[Conv2d] backward() called before forward()");

		// Per axis: the kernel, stride and padding are square, but the input need
		// not be, and the floor division can drop a row without dropping a column.
		// A 6x7 input at kernel 3, stride 2 needs output_padding 1 on the height
		// and 0 on the width.
		auto op_for = [&](size_t out_size, size_t in_size) {
			size_t const base = (out_size-1)*stride - 2*padding + dilation*(kernel_size-1) + 1;
			return in_size - base;
		};
		size_t const output_padding_h = op_for(delta.shape()[2], saved_input_shape[2]);
		size_t const output_padding_w = op_for(delta.shape()[3], saved_input_shape[3]);

		if(this->scaling)
			return backward_scaled(rounded, output_padding_h, output_padding_w);

		return transposed_convolution2d<BackwardT::nbits, BackwardT::es>(
			delta, weight.get_backward(), StdTensor<BackwardT>(),
			stride, padding, output_padding_h, output_padding_w, dilation, &w3
		);
	}

	void gradient(StdTensor<GradientT> const& delta) {
		if(this->scaling) {
			gradient_scaled(delta);
			return;
		}

		// Fix: when the forward floor division is not exact (e.g. kernel 3, stride 2),
		// convolution2d_gradient returns a kernel gradient that is larger than the
		// kernel (4x4 instead of 3x3). Since operator+= works on the flat index, that
		// silently corrupts the accumulated weight gradient. The correct gradient is
		// the top-left kernel_size x kernel_size block.
		StdTensor<GradientT> temp_weight_gradient =
			crop_weight_gradient(convolution2d_gradient(input, delta, stride, padding, dilation, &w2),
								 kernel_size, kernel_size);
		bool const biased = !bias_gradient.empty();
		StdTensor<GradientT> temp_bias_gradient = biased ? sum_last2(delta) : StdTensor<GradientT>();

		// If there are many samples
		if(input.dim()>1 && input.shape()[0]>1){
#ifndef POSITNN_CONV2D_GRADIENT_SUM		// defined: the sum over the batch, as before August 2026. Also in TransposedConv2d and BatchNorm2d
			temp_weight_gradient /= input.shape()[0];
#endif

			if(biased) {
				temp_bias_gradient = sum_first(temp_bias_gradient);
#ifndef POSITNN_CONV2D_GRADIENT_SUM
				temp_bias_gradient /= input.shape()[0];
#endif
			}
		}

		this->observe(delta);
		this->observe(temp_weight_gradient);
		if(biased)
			this->observe(temp_bias_gradient);

		weight_gradient += temp_weight_gradient;
		if(biased)
			bias_gradient += temp_bias_gradient;

		return;
	}

private:
	// The same with a scale for every tensor, see scale.hpp
	StdTensor<ForwardT> forward_scaled(StdTensor<ForwardT> const& x) {
		using W = scale::Wide<ForwardT>;
		StdTensor<ForwardT> const& w = weight.get_forward();
		int const exponent = x.exponent() + w.exponent();
		input = x;
		saved_input_shape = input.shape();
		StdTensor<W> y = convolution2d<W::nbits, W::es>(scale::wide(x), scale::wide(w), scale::with_exponent<W>(bias.get_forward(), exponent), stride, padding, 1, dilation, &w1);
		y.set_exponent(exponent);
		return scale::scaled<ForwardT>(y);
	}

	StdTensor<BackwardT> backward_scaled(StdTensor<BackwardT> const& delta, size_t const output_padding_h, size_t const output_padding_w) {
		using W = scale::Wide<BackwardT>;
		StdTensor<BackwardT> const& w = weight.get_backward();
		StdTensor<W> y = transposed_convolution2d<W::nbits, W::es>(scale::wide(delta), scale::wide(w), StdTensor<W>(), stride, padding, output_padding_h, output_padding_w, dilation, &w3);
		y.set_exponent(delta.exponent() + w.exponent());
		return scale::scaled<BackwardT>(y);
	}

	void gradient_scaled(StdTensor<GradientT> const& delta) {
		using W = scale::Wide<GradientT>;
		StdTensor<W> const d = scale::wide(delta);
		StdTensor<W> w = crop_weight_gradient(convolution2d_gradient(scale::wide(input), d, stride, padding, dilation, &w2), kernel_size, kernel_size);
		StdTensor<W> b = bias_gradient.empty() ? StdTensor<W>() : (input.dim()>1 && input.shape()[0]>1) ? sum_first(sum_last2(d)) : sum_last2(d);
		w.set_exponent(delta.exponent() + input.exponent());
		b.set_exponent(delta.exponent());

		if(input.dim()>1 && input.shape()[0]>1) {
			w /= input.shape()[0];
			if(!b.empty())
				b /= input.shape()[0];
		}

		weight_gradient += scale::plain<OptimizerT>(scale::scaled<GradientT>(w));
		if(!bias_gradient.empty())
			bias_gradient += scale::plain<OptimizerT>(scale::scaled<GradientT>(b));
	}

	size_t in_channels;
	size_t out_channels;
	size_t kernel_size;
	size_t stride;
	size_t padding;
	size_t dilation;
	MixedTensor<OptimizerT, ForwardT, BackwardT> weight;
	MixedTensor<OptimizerT, ForwardT> bias;
	StdTensor<GradientT> input;
	StdTensor<OptimizerT> weight_gradient;
	StdTensor<OptimizerT> bias_gradient;
	Window w1, w2, w3;
	std::vector<size_t> saved_input_shape;
};

#endif /* CONV2D_HPP */
