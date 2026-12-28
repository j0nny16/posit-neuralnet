#ifndef SIGMOID_HPP
#define SIGMOID_HPP

// General headers
#include <universal/number/posit/posit.hpp>

// Custom headers
#include "../tensor/StdTensor.hpp"
#include "../tensor/scale.hpp"
#include "../utils/utils.hpp"

// Namespaces
using namespace sw::universal;

template <typename ForwardT, typename BackwardT=ForwardT>
class Sigmoid {
public:	
	Sigmoid() { }

	StdTensor<ForwardT> forward(StdTensor<ForwardT> const& x, bool approximate=true) {
		if(x.exponent() != 0)
			return forward(scale::plain<ForwardT>(x), approximate);

		StdTensor<ForwardT> y(x.shape());

		for(size_t i=0, size=x.size(); i<size; i++) {
			if(approximate && ForwardT::es==0)
				y[i] = sigmoid_approx(x[i]);
			else {
				// Case split instead of 1/(1+exp(-x)): the argument of exp() is always
				// <= 0, so it can only underflow and the result saturates.
				//
				// With the library of 2020 the plain form gave NaR for very negative x:
				// exp() was computed as a double, and its overflow, inf, converts to NaR.
				// universal's exp() saturates at maxpos now, so other callers no longer
				// run into this (see Tanh.hpp for the second instance).
				if (x[i] >= ForwardT(0)) {
					y[i] = ForwardT(1) / (ForwardT(1) + exp(-x[i]));
				} else {
					auto exp_x = exp(x[i]);
					y[i] = exp_x / (ForwardT(1) + exp_x);
				}
			}
		}

		output = y;

		return y;
	}

	StdTensor<BackwardT> backward(StdTensor<BackwardT> const& w_delta) {
		StdTensor<BackwardT> deltaN = derivative();
		deltaN *= w_delta;
		return deltaN;
	}

	StdTensor<BackwardT> derivative() const {
		// TODO: protect against initialized output
		StdTensor<BackwardT> dx(output.shape());

		BackwardT pOne(1);

		for(size_t i=0, size=dx.size(); i<size; i++) {
			dx[i] = fam_corrected(pOne, -output[i], output[i]);
		}
		
		return dx;
	}

private:
	StdTensor<BackwardT> output;
};

#endif /* SIGMOID_HPP */
