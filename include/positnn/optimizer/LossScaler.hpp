#ifndef LOSSSCALER_HPP
#define LOSSSCALER_HPP

// Dynamic loss scaling: the loss, and with it every gradient, is multiplied by a power of two that follows the gradients during
// training. The usual rule waits for inf or NaN. Posits never get there, they stay at their largest number, so the rules here look
// at how the gradients lie in the range of the type.
//
//     CenteredLossScaler<B> scaler;         // B: the type of the backward pass
//     ...
//     scaler.backward(loss, model);         // instead of loss.backward(model). The loss should have a wider type than B
//     optimizer.step(scaler.scale());       // divides the gradients by the scale again
//     scaler.update();
//
// A rule of one's own: derive from LossScaler and write next().

// General headers
#include <algorithm>
#include <cmath>

// Custom headers
#include "../tensor/GradientCounts.hpp"
#include "../tensor/scale.hpp"

template <typename T>		// type of the backward pass
class LossScaler {
public:
	// The gradients are counted in every _every-th step. The scale stays between 2^-24 and 2^24, which posit<16,1> can hold
	explicit LossScaler(size_t const every=10) : _every(every) { }
	virtual ~LossScaler() { }

	double scale() const { return std::ldexp(1.0, _exponent); }
	int exponent() const { return _exponent; }
	void set_exponent(int const exponent) { _exponent = std::clamp(exponent, -24, 24); }

	template <typename Loss, typename Model>
	void backward(Loss& loss, Model& model) {
		// The scale is multiplied in before the derivative is rounded to T
		auto derivative = loss.derivative();
		derivative.set_exponent(derivative.exponent() + _exponent);

		_counting = _steps % _every == 0;
		if(_counting) {
			_counts.clear();
			model.observe_gradients(&_counts);
		}
		model.backward(scale::plain<T>(derivative));
		if(_counting)
			model.observe_gradients(nullptr);
	}

	void update() {
		if(_counting && _counts.numbers()>0)
			set_exponent(next(_counts));
		_counting = false;
		_steps++;
	}

	GradientCounts const& counts() const { return _counts; }

protected:
	// The new exponent of the scale, from gradients that were computed with exponent()
	virtual int next(GradientCounts const& counts) = 0;

private:
	size_t _every;
	size_t _steps = 0;
	int _exponent = 0;
	bool _counting = false;
	GradientCounts _counts;
};

// Brings as many gradients as possible to where posits are most precise, between 1/useed and useed, but only with scales that leave less
// than 0.1 % of them at the largest number. If there is none, the one that leaves the fewest there.
// Near the largest number posits are far apart, so the scale may swing by one octave around that limit.
// Without the limit the scale ran away once most gradients of a network had become tiny, and cut off the few that mattered
template <typename T>
class CenteredLossScaler : public LossScaler<T> {
public:
	using LossScaler<T>::LossScaler;

protected:
	int next(GradientCounts const& counts) override {
		int constexpr farthest = 8;			// the scale changes by at most 2^8 at once
		double constexpr allowed = 0.001;
		Row best = shifted(counts, 0);		// where two are equally good, the smaller change wins
		for(int i=1; i<=farthest; i++)
			for(int const shift : { i, -i }) {
				Row const r = shifted(counts, shift);
				bool const fits = r.over<allowed, best_fits = best.over<allowed;
				if(fits!=best_fits ? fits : !fits ? r.over<best.over
						: r.precise>best.precise || (r.precise==best.precise && r.under<best.under))
					best = r;
			}
		return this->exponent() + best.shift;
	}

private:
	// The shares of the gradients at the smallest and at the largest number, and in the precise range, after a change of the scale
	struct Row { int shift; double under, over, precise; };

	static Row shifted(GradientCounts const& counts, int const shift) {
		int constexpr limit = GradientCounts::limit<T>(), useed = 1 << T::es;
		Row r{shift, 0, 0, 0};
		for(int e=-GradientCounts::range; e<GradientCounts::range; e++) {
			double const n = double(counts.at(e)) / double(counts.numbers());
			int const to = std::clamp(e, -limit, limit) + shift;
			if(to<=-limit) r.under += n;
			else if(to>=limit) r.over += n;
			else if(-useed<=to && to<useed) r.precise += n;
		}
		return r;
	}
};

#endif /* LOSSSCALER_HPP */
