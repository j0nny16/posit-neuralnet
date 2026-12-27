#ifndef RELU_HPP
#define RELU_HPP

// General headers
#include <universal/number/posit/posit.hpp>

// Custom headers
#include "../tensor/StdTensor.hpp"
#include "../utils/arrays.hpp"

// Namespaces
using namespace sw::universal;

class ReLU {
public:	
	ReLU() { }

	template <typename T>
	StdTensor<T> forward(StdTensor<T> x) {
		zero.resize(x.size());
		arrays::rectify(x.size(), x.data(), zero.data());

		return x;
	}

	template <typename T>
	StdTensor<T> backward(StdTensor<T> delta) {
		arrays::clear_where(delta.size(), delta.data(), zero.data());

		return delta;
	}

private:
	std::vector<unsigned char> zero;
};

#endif /* RELU_HPP */
