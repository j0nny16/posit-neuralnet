#ifndef DROPOUT_HPP
#define DROPOUT_HPP

// General headers
#include <random>
#include <universal/number/posit/posit.hpp>

// Custom headers
#include "Layer.hpp"
#include "../tensor/StdTensor.hpp"
#include "../utils/parallel.hpp"

// Namespaces
using namespace sw::universal;

template <typename OptimizerT>
class Dropout : public Layer<OptimizerT> {
public:
	Dropout(float _p=0.5) :
		p(_p),
		distribution(_p)
	{
		generator.seed(std::chrono::system_clock::now().time_since_epoch().count());
	}

	// The same zeros in every run. Without it they depend on the time
	void seed(std::default_random_engine::result_type const value) {
		generator.seed(value);
		distribution.reset();
	}

	template <typename T>
	StdTensor<T> forward(StdTensor<T>& x) {
		if(Layer<OptimizerT>::training) {
			zero.resize(x.size());
			std::generate(zero.begin(), zero.end(), [&]{ return distribution(generator); });

			return dropout(x);
		}

		return x;
	}

	template <typename T>
	StdTensor<T> backward(StdTensor<T>& x) {
		if(x.size() != zero.size()) {
			std::cerr << "ERROR: size of x should be " << zero.size() << " instead of " << x.size() << std::endl;
			return x;
		}

		return dropout(x);
	}

private:

	template <typename T>
	StdTensor<T> dropout(StdTensor<T> x) {
		T const scale = 1/(1-T(p));

		parallel_blocks(x.size(), 4096, 64, [&](size_t const begin, size_t const end) {
			for(size_t i=begin; i<end; i++) {
				if(zero[i]){
					x[i].setzero();
				}
				else{
					x[i] *= scale;
				}
			}
		});

		return x;
	}

	float p;
	std::default_random_engine generator;
	std::bernoulli_distribution distribution;
	std::vector<bool> zero;
};

#endif /* DROPOUT_HPP */
