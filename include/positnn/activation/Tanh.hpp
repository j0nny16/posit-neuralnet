#ifndef TANH_HPP
#define TANH_HPP

// General headers
#include <universal/number/posit/posit.hpp>

// Custom headers
#include "../tensor/StdTensor.hpp"
#include "../tensor/scale.hpp"
#include "../utils/utils.hpp"

// Namespaces
using namespace sw::universal;

template <typename ForwardT, typename BackwardT=ForwardT>
class Tanh {
public:	
	Tanh() { }

	StdTensor<ForwardT> forward(StdTensor<ForwardT> const& x, bool approximate=true) {
		if(x.exponent() != 0)
			return forward(scale::plain<ForwardT>(x), approximate);

		StdTensor<ForwardT> y(x.shape());
		
		for(size_t i=0, size=x.size(); i<size; i++) {
			if(approximate && ForwardT::es==0) {
				y[i] = tanh_approx(x[i]);
			}
			else {
				// The nearest posit to tanh(x), from the library. The formula (1 - e^-2x) / (1 + e^-2x), which was
				// here before, loses it for small x: e^-2x rounds to a posit next to 1 or to 1 itself, and the
				// subtraction leaves nothing but this rounding. tanh(1/64) was 0 with posit<8,2>.
				y[i] = tanh(x[i]);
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
