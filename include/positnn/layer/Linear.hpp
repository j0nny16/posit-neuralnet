#ifndef LINEAR_HPP
#define LINEAR_HPP

// General headers
#include <cmath>

// Custom headers
#include "init.hpp"
#include "Layer.hpp"
#include "../tensor/matrix.hpp"
#include "../tensor/MixedTensor.hpp"
#include "../tensor/sum.hpp"
#include "../tensor/StdTensor.hpp"

template <typename OptimizerT, typename ForwardT=OptimizerT, typename BackwardT=ForwardT, typename GradientT=BackwardT>
class Linear : public Layer<OptimizerT> {
// TODO: permit linear layer with no bias
public:
	Linear(size_t in, size_t out) :
		weight({out, in}),
		bias(out),
		weight_gradient({out, in}),
		bias_gradient(out)
	{
		this->register_parameter(weight, weight_gradient);
		this->register_parameter(bias, bias_gradient);

		reset_parameters();
	}

	void reset_parameters() {
		kaiming_uniform<OptimizerT, float>(weight.get_optimizer(), std::sqrt(5));
		
		float bound = calculate_correct_fan<OptimizerT, float>(weight.get_optimizer(), Mode::fan_in);
		bound = 1.0 / std::sqrt(bound);
		set_uniform<OptimizerT, float>(bias.get_optimizer(), -bound, bound);
	}

	void scale_tensors(bool const on=true) override {
		Layer<OptimizerT>::scale_tensors(on);
		weight.scale_tensors(on);
		bias.scale_tensors(on);
	}

	template <typename OtherT>
	StdTensor<ForwardT> forward(StdTensor<OtherT> const& x) {
		if(this->scaling)
			return forward_scaled(scale::normalized<ForwardT>(x));

		input = x;
		return matmul_row_add<ForwardT::nbits, ForwardT::es>(x, weight.get_forward(), bias.get_forward());
	}

	template <typename OtherT>
	StdTensor<BackwardT> backward(StdTensor<OtherT> const& delta) {
		if(this->scaling) {
			StdTensor<BackwardT> const d = scale::normalized<BackwardT>(delta);
			gradient(d);
			return backward_scaled(d);
		}
		gradient(delta);
		return matmul<BackwardT::nbits, BackwardT::es>(delta, weight.get_backward());
	}

	void gradient(StdTensor<GradientT> const& delta) {
		if(this->scaling) {
			gradient_scaled(delta);
			return;
		}
		StdTensor<GradientT> temp_weight_gradient = matmul_col(delta, input);
		StdTensor<GradientT> temp_bias_gradient = delta;

		if(input.dim()>1 && input.shape()[0]>1){
		// If there are many samples
			temp_weight_gradient /= input.shape()[0];

			temp_bias_gradient = sum_first(temp_bias_gradient);
			temp_bias_gradient /= input.shape()[0];
		}

		this->observe(delta);
		this->observe(temp_weight_gradient);
		this->observe(temp_bias_gradient);

		weight_gradient += temp_weight_gradient;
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
		StdTensor<W> y = matmul_row_add<W::nbits, W::es>(scale::wide(x), scale::wide(w), scale::with_exponent<W>(bias.get_forward(), exponent));
		y.set_exponent(exponent);
		return scale::scaled<ForwardT>(y);
	}

	StdTensor<BackwardT> backward_scaled(StdTensor<BackwardT> const& delta) {
		using W = scale::Wide<BackwardT>;
		StdTensor<BackwardT> const& w = weight.get_backward();
		StdTensor<W> y = matmul<W::nbits, W::es>(scale::wide(delta), scale::wide(w));
		y.set_exponent(delta.exponent() + w.exponent());
		return scale::scaled<BackwardT>(y);
	}

	void gradient_scaled(StdTensor<GradientT> const& delta) {
		using W = scale::Wide<GradientT>;
		StdTensor<W> const d = scale::wide(delta);
		StdTensor<W> w = matmul_col<W::nbits, W::es>(d, scale::wide(input));
		StdTensor<W> b = (input.dim()>1 && input.shape()[0]>1) ? sum_first(d) : d;
		w.set_exponent(delta.exponent() + input.exponent());
		b.set_exponent(delta.exponent());

		if(input.dim()>1 && input.shape()[0]>1) {
			w /= input.shape()[0];
			b /= input.shape()[0];
		}

		weight_gradient += scale::plain<OptimizerT>(scale::scaled<GradientT>(w));
		bias_gradient += scale::plain<OptimizerT>(scale::scaled<GradientT>(b));
	}

	MixedTensor<OptimizerT, ForwardT, BackwardT> weight;
	MixedTensor<OptimizerT, ForwardT> bias;
	StdTensor<GradientT> input;
	StdTensor<OptimizerT> weight_gradient;
	StdTensor<OptimizerT> bias_gradient;
};

#endif /* LINEAR_HPP */
