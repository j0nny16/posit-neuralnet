#ifndef AVGPOOL2D_HPP
#define AVGPOOL2D_HPP

// General headers
#include <universal/number/posit/posit.hpp>

// Custom headers
//#include "Layer.hpp"
#include "../tensor/averagepool.hpp"
#include "../tensor/StdTensor.hpp"

// Namespaces
using namespace sw::universal;

template <typename ForwardT, typename BackwardT=ForwardT>
class AvgPool2d {
//class AvgPool2d : public Layer<Posit> {
public:
	AvgPool2d(size_t _kernel_size, size_t _stride, size_t _padding=0) :
		kernel_size(_kernel_size),
		padding(_padding)
	{ 
		if(_stride==0)
			stride = _kernel_size;
	}

	StdTensor<ForwardT> forward(StdTensor<ForwardT> const& x) {
		input_shape = x.shape();
		StdTensor<ForwardT> y = averagepool2d(x, kernel_size, stride, padding, &w1);
		y.set_exponent(x.exponent());
		return y;
	}

	StdTensor<BackwardT> backward(StdTensor<BackwardT> const& delta) {
		// set deltaN_1 by blocks to the value of delta
		StdTensor<BackwardT> y = averagepool2d_backward(delta, input_shape, kernel_size, stride, padding, &w2);
		y.set_exponent(delta.exponent());
		return y;
	}

private:
	size_t kernel_size;
	size_t stride;
	size_t padding;
	std::vector<size_t> input_shape;
	Window w1, w2;
};

#endif /* AVGPOOL2D_HPP */
