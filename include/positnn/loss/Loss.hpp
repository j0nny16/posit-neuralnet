#ifndef LOSS_HPP
#define LOSS_HPP

// Custom headers
#include "../tensor/StdTensor.hpp"
#include "../tensor/scale.hpp"

// Namespaces
using namespace sw::universal;

enum class Reduction {Mean, Sum};

template <typename BackwardT, typename lossT=float>
class Loss{
public:
	Loss() {}
	virtual ~Loss() {}

	template <typename Model>
	void backward(Model& model, double loss_scale=1.0) {
		StdTensor<BackwardT> dloss = derivative();

		if (loss_scale != 1.0) {
			dloss *= BackwardT(loss_scale);
		}

		model.backward(dloss);

		return;
	}

	// The same for a model after scale_tensors(): the derivative gets a scale of its own before it is rounded to the type
	// ModelT that the model takes. BackwardT should be wider than ModelT then
	template <typename ModelT, typename Model>
	void backward_scaled(Model& model, double loss_scale=1.0) {
		StdTensor<BackwardT> dloss = derivative();

		if (loss_scale != 1.0) {
			dloss *= BackwardT(loss_scale);
		}

		model.backward(scale::scaled<ModelT>(dloss));
	}

	virtual StdTensor<BackwardT> derivative(){
		return StdTensor<BackwardT>();
	}

	template <typename CustomType>
	CustomType item() const {
		return CustomType(loss);
	}

	lossT item() const {
		return loss;
	}

protected:
	lossT loss=0;
};

#endif /* LOSS_HPP */
