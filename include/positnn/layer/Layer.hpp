#ifndef LAYER_HPP
#define LAYER_HPP

// General headers
#include <cmath>

// Custom headers
#include "init.hpp"
#include "Parameter.hpp"
#include "../tensor/GradientCounts.hpp"
#include "../tensor/MixedTensor.hpp"
#include "../tensor/StdTensor.hpp"

template <typename Posit>	// Data format to be used in optimizer
class Layer {
public:
	Layer()	{}
	virtual ~Layer() {}

	void zero_grad() {
		for(Parameter<Posit>& p : _parameters){
			p.gradient.clear();
		}
	}

	std::vector<Parameter<Posit>>& parameters() {
		return _parameters;
	}

	void register_parameter(StdTensor<Posit>& _weight, StdTensor<Posit>& _gradient) {
		_parameters.push_back( Parameter<Posit>(_weight, _gradient) );
	}

	void register_parameter(Parameter<Posit>& p) {
		_parameters.push_back(p);
	}

	void register_parameter(std::vector<Parameter<Posit>>& ps) {
		for(Parameter<Posit>& p : ps){
			_parameters.push_back(p);
		}
	}

	template <typename ForwardT, typename BackwardT=ForwardT>
	void register_parameter(MixedTensor<Posit, ForwardT, BackwardT>& _weight, StdTensor<Posit>& _gradient) {
		_parameters.push_back( Parameter<Posit>(_weight, _gradient) );
	}
	/*
	template <typename MixedTensor>
	void register_parameter(MixedTensor& _weight, StdTensor<Posit>& _gradient) {
		_parameters.push_back( Parameter<Posit>(_weight, _gradient) );
	}
	*/

	void register_module(Layer<Posit>& layer) {
		register_parameter(layer.parameters());
		modules.push_back(&layer);	
	}

	template <typename PositFile=Posit>
	void write(std::ostream& out) {
		for(Parameter<Posit>& p : _parameters) {
			p.weight.template write<PositFile>(out);
		}
	}

	template <typename PositFile=Posit>
	void read(std::istream& in) {
		for(Parameter<Posit>& p : _parameters) {
			p.weight.template read<PositFile>(in);
			p.update();
		}
	}

	void train() {
		training = true;
		for(Layer<Posit>* layer : modules)
			layer->train();
	}

	void eval() {
		training = false;
		for(Layer<Posit>* layer : modules)
			layer->eval();
	}

	// One scale for every tensor of weights, activations and gradients (scale.hpp), in this layer and all layers in it. Changes
	// the results. Call it before training or after changing the weights
	virtual void scale_tensors(bool const on=true) {
		scaling = on;
		for(Layer<Posit>* layer : modules)
			layer->scale_tensors(on);
	}

	// Layers with weights add the gradients they get and those of their weights to counts, until this is called with nullptr.
	// For LossScaler. Does not change any result
	void observe_gradients(GradientCounts* const counts) {
		observer = counts;
		for(Layer<Posit>* layer : modules)
			layer->observe_gradients(counts);
	}

protected:
	template <typename T>
	void observe(StdTensor<T> const& gradient) {
		if(observer != nullptr)
			observer->add(gradient);
	}

	std::vector<Parameter<Posit>> _parameters;
	std::vector<Layer<Posit>*> modules;
	bool training = false;
	bool scaling = false;
	GradientCounts* observer = nullptr;
};

#endif /* LAYER_HPP */
