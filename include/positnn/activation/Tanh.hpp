#ifndef TANH_HPP
#define TANH_HPP

// General headers
#include <universal/number/posit/posit.hpp>

// Custom headers
#include "../tensor/StdTensor.hpp"
#include "../utils/utils.hpp"

// Namespaces
using namespace sw::universal;

template <typename ForwardT, typename BackwardT=ForwardT>
class Tanh {
public:	
	Tanh() { }

	StdTensor<ForwardT> forward(StdTensor<ForwardT> const& x, bool approximate=true) {
		StdTensor<ForwardT> y(x.shape());
		
		for(size_t i=0, size=x.size(); i<size; i++) {
			if(approximate && ForwardT::es==0) {
				y[i] = tanh_approx(x[i]);
			}
			else {
				// Case split instead of (e^x - e^-x)/(e^x + e^-x): for large |x| one
				// of the two calls evaluates exp() at a large positive argument. That
				// was NaR with the library of 2020, as in Sigmoid.hpp, and is maxpos
				// today, so that the plain form would still be maxpos/maxpos.
				//
				//   x >= 0:  tanh(x) = (1 - e^-2x) / (1 + e^-2x)
				//   x <  0:  tanh(x) = (e^2x - 1) / (e^2x + 1)
				//
				// The argument of exp() is now always <= 0, so it can only underflow
				// and the result saturates at +-1 as it should.
				ForwardT const two(2);
				if(x[i].isneg()) {
					ForwardT const e = exp(two*x[i]);
					y[i] = (e - ForwardT(1)) / (e + ForwardT(1));
				}
				else {
					ForwardT const e = exp(-two*x[i]);
					y[i] = (ForwardT(1) - e) / (ForwardT(1) + e);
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
			dx[i] = fma(output[i], -output[i], pOne);
		}
		
		return dx;
	}

private:
	StdTensor<BackwardT> output;
};

#endif /* TANH_HPP */
