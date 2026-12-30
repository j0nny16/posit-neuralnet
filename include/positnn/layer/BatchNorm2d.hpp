#ifndef BATCHNORM2D_HPP
#define BATCHNORM2D_HPP

// ============================================================================
//  BatchNorm2d  --  batch normalization for 4D tensors [N, C, H, W].
//
//  Statistics are computed PER CHANNEL over N*H*W elements (PyTorch semantics).
//  This cannot be reduced to BatchNorm1d: BatchNorm1d assumes the feature index
//  is the fastest-running one (layout [N, F]), whereas under NCHW the channel
//  advances with a stride of H*W.
//
//  Mixed precision follows Conv2d/TransposedConv2d (OptimizerT/ForwardT/
//  BackwardT/GradientT) rather than BatchNorm1d, which uses a single posit type.
//  Otherwise the one layer that rescales every activation would run at a
//  different precision than the rest of the forward path, which hides exactly
//  the effect a format comparison is trying to measure.
//
//  The sums go through the quire (exact accumulation, one rounding at the end).
//  That matters here because a channel sum spans N*H*W terms, e.g. 64*7*7 =
//  3136 for a small discriminator.
//
//  Training:
//      mean[c]  = 1/M * sum(x)                     M = N*H*W
//      var[c]   = 1/M * sum((x-mean)^2)            (biased, used to normalize)
//      x_norm   = (x - mean) / sqrt(var + eps)
//      y        = gamma[c] * x_norm + beta[c]
//      running_mean = (1-momentum)*running_mean + momentum*mean
//      running_var  = (1-momentum)*running_var  + momentum*var*M/(M-1)  (unbiased)
//
//  Backward (delta = dL/dy):
//      dbeta[c]  = sum(delta)
//      dgamma[c] = sum(delta * x_norm)
//      dx = gamma[c] / (M*stddev[c]) * (M*delta - dbeta[c] - x_norm*dgamma[c])
//
//  All numbers that belong to a channel (mean, deviation, running statistics, gamma, beta and their gradients) are
//  ForwardT or BackwardT by default. With 8 bits that hurts: a running mean stands still, as a tenth of a difference is
//  less than its spacing, and M = 131072 does not fit into posit<8,1>. wide_channels() keeps these few numbers in
//  OptimizerT, and every element is rounded once. scale_tensors() (tensor/scale.hpp) includes that.
//
//  The gradients of the parameters are divided by the batch size N, as in all layers here: the layers take
//  the mean, not the losses. With POSITNN_CONV2D_GRADIENT_SUM they are sums, as those of Conv2d.
// ============================================================================

// General headers
#include <cmath>
#include <stdexcept>
#include <universal/number/posit/posit.hpp>

// Custom headers
#include "Layer.hpp"
#include "../tensor/channels.hpp"
#include "../tensor/MixedTensor.hpp"
#include "../tensor/scale.hpp"
#include "../tensor/StdTensor.hpp"
#include "../utils/arrays.hpp"
#include "../utils/parallel.hpp"
#include "../utils/Quire.hpp"

// Namespaces
using namespace sw::universal;

template <typename OptimizerT, typename ForwardT=OptimizerT, typename BackwardT=ForwardT, typename GradientT=BackwardT>
class BatchNorm2d : public Layer<OptimizerT> {
public:
	BatchNorm2d(size_t _num_features, double _eps=1e-5, double _momentum=0.1,
				bool _affine=true, bool _track_running_stats=true) :
		num_features(_num_features),
		eps(_eps), momentum(_momentum),
		affine(_affine), track_running_stats(_track_running_stats),
		gamma(_num_features), beta(_num_features),
		gamma_gradient(_num_features), beta_gradient(_num_features),
		running_mean(_num_features), running_variance(_num_features),
		mean(_num_features), stddev(_num_features)
	{
		this->register_parameter(gamma, gamma_gradient);
		this->register_parameter(beta, beta_gradient);

		reset_parameters();
	}

	void reset_parameters() {
		// PyTorch init: gamma=1, beta=0, running_mean=0, running_var=1
		gamma.get_optimizer().set(OptimizerT(1));
		beta.get_optimizer().set(OptimizerT(0));
		gamma.update();
		beta.update();

		running_mean.set(ForwardT(0));
		running_variance.set(ForwardT(1));
	}

	// Numbers of a channel in OptimizerT. Before the first forward(). For elements of up to 16 bits, whose products are
	// exact in double
	void wide_channels(bool const on=true) {
		if(on && (ForwardT::nbits>16 || BackwardT::nbits>16))
			throw std::invalid_argument("[BatchNorm2d] wide_channels() is for elements of up to 16 bits");
		wide = on;
		wide_mean.assign(num_features, OptimizerT(0));
		wide_variance.assign(num_features, OptimizerT(1));
	}

	void scale_tensors(bool const on=true) override {
		Layer<OptimizerT>::scale_tensors(on);
		if(on && !wide)
			wide_channels();
	}

	// -----------------------------------------------------------------------
	//  Forward
	// -----------------------------------------------------------------------
	StdTensor<ForwardT> forward(StdTensor<ForwardT> const& x) {
		if(x.exponent() != 0 && !wide)
			throw std::invalid_argument("[BatchNorm2d] needs scale_tensors() for a tensor with a scale (scale.hpp)");
		if(x.dim() != 4)
			throw std::invalid_argument("BatchNorm2d expects a 4D tensor [N,C,H,W]");
		if(x.shape()[1] != num_features)
			throw std::invalid_argument("BatchNorm2d: channel count does not match num_features");

		batch      = x.shape()[0];
		spatial    = x.shape()[2] * x.shape()[3];
		size_t const M = batch * spatial;

		if(wide)
			return forward_wide(x);

		StdTensor<ForwardT> y(x.shape());

		if(Layer<OptimizerT>::training || !track_running_stats) {
			StdTensor<ForwardT> variance(num_features);
			calculate_mean_variance(x, mean, variance, M);

			for(size_t c=0; c<num_features; c++)
				stddev[c] = sqrt(variance[c] + ForwardT(eps));

			if(track_running_stats)
				update_running_stats(mean, variance, M);

			normalize(x, y, mean, stddev);

			// x_norm is needed in the backward pass, so keep a copy in BackwardT
			x_norm = StdTensor<BackwardT>(y);
		}
		else {
			StdTensor<ForwardT> eval_stddev(num_features);
			for(size_t c=0; c<num_features; c++)
				eval_stddev[c] = sqrt(running_variance[c] + ForwardT(eps));

			normalize(x, y, running_mean, eval_stddev);

			// What an earlier batch left does not belong to this one
			x_norm = StdTensor<BackwardT>();
		}

		if(affine) {
			StdTensor<ForwardT>& g = gamma.get_forward();
			StdTensor<ForwardT>& b = beta.get_forward();

			// gamma*x_norm + beta as a fused multiply-add: one rounding instead of two
			if constexpr(has_vectors<ForwardT>) {
				vectorized::scale_shift(channels(), g.data(), b.data(), y.data());
			}
			else {
				for(size_t i=0, size=y.size(); i<size; i++) {
					size_t const c = channel_of(i);
					y[i] = fma(y[i], g[c], b[c]);
				}
			}
		}

		return y;
	}

	// -----------------------------------------------------------------------
	//  Backward
	// -----------------------------------------------------------------------
	StdTensor<BackwardT> backward(StdTensor<BackwardT> const& delta) {
		if(x_norm.empty())
			throw std::runtime_error("[BatchNorm2d] backward() needs a forward() in training mode: call train() first");
		if(delta.shape() != x_norm.shape())
			throw std::invalid_argument("[BatchNorm2d] backward(): the gradient does not have the shape of the output");

		size_t const M = batch * spatial;

		if(wide)
			return backward_wide(delta);

		// Channel sums: sum(delta) and sum(delta*x_norm). These are the gradients of
		// beta and gamma before the mean, so they are computed once and then reused
		// for the input gradient.
		StdTensor<BackwardT> sum_delta(num_features);
		StdTensor<BackwardT> sum_delta_xnorm(num_features);
		channel_sums(delta, sum_delta, sum_delta_xnorm);

		if(affine)
			accumulate_gradients(sum_delta, sum_delta_xnorm);

		StdTensor<BackwardT>& g = gamma.get_backward();
		StdTensor<BackwardT> dx(delta.shape());

		// Per-channel prefactor: gamma / (M * stddev)
		StdTensor<BackwardT> factor(num_features);
		for(size_t c=0; c<num_features; c++) {
			BackwardT const denom = BackwardT(stddev[c]) * BackwardT(M);
			factor[c] = (affine ? g[c] : BackwardT(1)) / denom;
		}

		BackwardT const pM(M);

		if constexpr(has_vectors<BackwardT>) {
			// The same sum with the signs in its factors
			StdTensor<BackwardT> minus_sum(num_features), minus_sum_xnorm(num_features);
			for(size_t c=0; c<num_features; c++) {
				minus_sum[c] = -sum_delta[c];
				minus_sum_xnorm[c] = -sum_delta_xnorm[c];
			}
			vectorized::combine(	channels(), delta.data(), pM, x_norm.data(), minus_sum_xnorm.data(),
									minus_sum.data(), factor.data(), dx.data()	);
			return dx;
		}

		Quire<BackwardT::nbits, BackwardT::es> q;

		for(size_t i=0, size=delta.size(); i<size; i++) {
			size_t const c = channel_of(i);

			// M*delta - sum_delta - x_norm*sum_delta_xnorm  (exact, in the quire)
			q = Quire_mul(delta[i], pM);
			q -= sum_delta[c];
			q -= Quire_mul(x_norm[i], sum_delta_xnorm[c]);
			dx[i] = to_posit(q);

			dx[i] *= factor[c];
		}

		return dx;
	}

	// -----------------------------------------------------------------------
	//  Save/load: the running statistics on top of the parameters
	// -----------------------------------------------------------------------
	template <typename PositFile=OptimizerT>
	void write(std::ostream& out) {
		only_narrow();
		Layer<OptimizerT>::template write<PositFile>(out);
		running_mean.template write<PositFile>(out);
		running_variance.template write<PositFile>(out);
	}

	template <typename PositFile=OptimizerT>
	void read(std::istream& in) {
		only_narrow();
		Layer<OptimizerT>::template read<PositFile>(in);
		running_mean.template read<PositFile>(in);
		running_variance.template read<PositFile>(in);
	}

	// The running statistics alone, without gamma/beta.
	//
	// Needed when the layer sits inside a larger network: that network's
	// Layer::write does store every registered parameter, including this layer's
	// gamma and beta, but it knows nothing about running_mean/running_variance.
	// Those are buffers rather than parameters, and since `write` is a template
	// it cannot be virtual, so the network cannot forward the call to the layer.
	// Without these two calls a reloaded network produces different values in
	// eval() mode than it did before saving.
	template <typename PositFile=OptimizerT>
	void write_running(std::ostream& out) {
		only_narrow();
		running_mean.template write<PositFile>(out);
		running_variance.template write<PositFile>(out);
	}

	template <typename PositFile=OptimizerT>
	void read_running(std::istream& in) {
		only_narrow();
		running_mean.template read<PositFile>(in);
		running_variance.template read<PositFile>(in);
	}

	void only_narrow() const {
		if(wide)
			throw std::logic_error("[BatchNorm2d] saving is not there yet for wide_channels()");
	}

	// Access for tests and for importing PyTorch buffers.
	StdTensor<ForwardT>& get_running_mean()     { return running_mean; }
	StdTensor<ForwardT>& get_running_variance() { return running_variance; }

private:
	// -----------------------------------------------------------------------
	//  With the numbers of a channel in OptimizerT. The elements are taken as doubles, exactly. Sums of them and of
	//  their products are exact as well, unless they span more than 53 bits. std::fma, so that every compiler and
	//  processor computes the same
	// -----------------------------------------------------------------------
	static OptimizerT kept(double const x) { return OptimizerT(x); }

	// function(c, from, n): n elements from flat index `from` on, all of channel c. Channels in parallel
	template <typename Function>
	void for_channels(Function&& function) const {
		parallel_for(num_features, [&](size_t const c) {
			for(size_t n=0; n<batch; n++)
				function(c, (n*num_features + c) * spatial, spatial);
		});
	}

	// A tensor from value(c, x[i], i) for all elements. scaled: with the exponent that suits it, like scale::scaled
	template <typename To, typename T, typename Value>
	StdTensor<To> elements(StdTensor<T> const& x, int exponent, bool const scaled, Value&& value) const {
		size_t constexpr part = 1024;
		if(scaled) {
			std::vector<double> squares(num_features);
			for_channels([&](size_t const c, size_t const from, size_t const n) {
				double v[part];
				for(size_t at=0; at<n; at+=part) {
					size_t const m = std::min(part, n-at);
					arrays::convert(m, x.data()+from+at, v);
					double sum = 0;
					for(size_t i=0; i<m; i++) {
						double const y = value(c, v[i], from+at+i);
						sum = std::fma(y, y, sum);
					}
					squares[c] += sum;
				}
			});
			double sum = 0;
			for(double const s : squares)
				sum += s;
			if(sum>0 && std::isfinite(sum))
				exponent = static_cast<int>(std::lround(std::log2(std::sqrt(sum/double(x.size())) / scale::target)));
		}
		double const factor = std::ldexp(1.0, -exponent);
		StdTensor<To> y(x.shape());
		for_channels([&](size_t const c, size_t const from, size_t const n) {
			double v[part];
			for(size_t at=0; at<n; at+=part) {
				size_t const m = std::min(part, n-at);
				arrays::convert(m, x.data()+from+at, v);
				for(size_t i=0; i<m; i++)
					v[i] = value(c, v[i], from+at+i) * factor;
				arrays::convert(m, v, y.data()+from+at);
			}
		});
		y.set_exponent(exponent);
		return y;
	}

	StdTensor<ForwardT> forward_wide(StdTensor<ForwardT> const& x) {
		bool const learns = Layer<OptimizerT>::training || !track_running_stats;
		double const M = double(batch*spatial), unit = std::ldexp(1.0, x.exponent());
		std::vector<double> mean_c(num_features), deviation(num_features), factor(num_features), shift(num_features);
		if(learns) {
			std::vector<double> sums(num_features), squares(num_features);
			for_channels([&](size_t const c, size_t const from, size_t const n) {
				size_t constexpr part = 1024;
				double v[part], sum = 0, square = 0;
				for(size_t at=0; at<n; at+=part) {
					size_t const m = std::min(part, n-at);
					arrays::convert(m, x.data()+from+at, v);
					for(size_t i=0; i<m; i++) {
						sum += v[i];
						square = std::fma(v[i], v[i], square);
					}
				}
				sums[c] += sum;
				squares[c] += square;
			});
			double const m = momentum, bessel = (M>1) ? M/(M-1) : 1;
			for(size_t c=0; c<num_features; c++) {
				double const mu = sums[c]/M;
				double const variance = std::fmax(std::fma(-mu, mu, squares[c]/M), 0.0) * unit*unit;
				mean_c[c] = double(kept(mu*unit));
				deviation[c] = double(kept(std::sqrt(variance + eps)));
				if(track_running_stats) {
					wide_mean[c] = kept(std::fma(1-m, double(wide_mean[c]), m*mean_c[c]));
					wide_variance[c] = kept(std::fma(1-m, double(wide_variance[c]), m*(variance*bessel)));
				}
			}
		}
		else for(size_t c=0; c<num_features; c++) {
			mean_c[c] = double(wide_mean[c]);
			deviation[c] = double(kept(std::sqrt(double(wide_variance[c]) + eps)));
		}
		StdTensor<OptimizerT> const& g = gamma.get_optimizer();
		StdTensor<OptimizerT> const& b = beta.get_optimizer();
		for(size_t c=0; c<num_features; c++) {
			factor[c] = double(kept((affine ? double(g[c]) : 1.0) / deviation[c]));
			shift[c] = affine ? double(b[c]) : 0.0;
		}

		bool const scaling = Layer<OptimizerT>::scaling;
		wide_deviation = deviation;
		x_norm = learns ? elements<BackwardT>(x, 0, scaling, [&](size_t const c, double const v, size_t) { return std::fma(v, unit, -mean_c[c]) / deviation[c]; })
						: StdTensor<BackwardT>();
		return elements<ForwardT>(x, 0, scaling, [&](size_t const c, double const v, size_t) { return std::fma(std::fma(v, unit, -mean_c[c]), factor[c], shift[c]); });
	}

	StdTensor<BackwardT> backward_wide(StdTensor<BackwardT> const& delta) {
		double const M = double(batch*spatial), unit = std::ldexp(1.0, x_norm.exponent());
		std::vector<double> sums(num_features), products(num_features), factor(num_features);
		for_channels([&](size_t const c, size_t const from, size_t const n) {
			size_t constexpr part = 1024;
			double d[part], v[part], sum = 0, product = 0;
			for(size_t at=0; at<n; at+=part) {
				size_t const m = std::min(part, n-at);
				arrays::convert(m, delta.data()+from+at, d);
				arrays::convert(m, x_norm.data()+from+at, v);
				for(size_t i=0; i<m; i++) {
					sum += d[i];
					product = std::fma(d[i], v[i], product);
				}
			}
			sums[c] += sum;
			products[c] += product;
		});
#ifdef POSITNN_CONV2D_GRADIENT_SUM		// with scales the other layers always take the mean
		double const samples = Layer<OptimizerT>::scaling ? double(batch) : 1.0;
#else
		double const samples = double(batch);
#endif
		// both sums without the exponent of delta: that of the result gets it
		for(size_t c=0; c<num_features; c++) {
			sums[c] = double(kept(sums[c]/M));
			products[c] = double(kept(products[c]*unit/M));
			factor[c] = double(kept((affine ? double(gamma.get_optimizer()[c]) : 1.0) / wide_deviation[c]));
			if(affine) {
				beta_gradient[c] += kept(std::ldexp(sums[c]*M/samples, delta.exponent()));
				gamma_gradient[c] += kept(std::ldexp(products[c]*M/samples, delta.exponent()));
			}
		}
		BackwardT const* const norm = x_norm.data();
		StdTensor<BackwardT> dx = elements<BackwardT>(delta, 0, Layer<OptimizerT>::scaling, [&](size_t const c, double const d, size_t const i) {
			return factor[c] * std::fma(-double(norm[i])*unit, products[c], d - sums[c]);
		});
		dx.set_exponent(dx.exponent() + delta.exponent());
		return dx;
	}

	// Channel of a flat index under layout [N, C, H, W]
	inline size_t channel_of(size_t i) const {
		return (i / spatial) % num_features;
	}

	// Whether there is fast code for a type
	template <typename T>
	static constexpr bool has_vectors = vectorized::has_products<T::nbits, T::es>;

	vectorized::Channels channels() const {
		return {batch, num_features, spatial};
	}

	void calculate_mean_variance(StdTensor<ForwardT> const& x,
								 StdTensor<ForwardT>& mean_out,
								 StdTensor<ForwardT>& variance_out,
								 size_t const M) {
		constexpr unsigned nbits = ForwardT::nbits;
		constexpr unsigned es    = ForwardT::es;

		if constexpr(has_vectors<ForwardT>) {
			vectorized::mean_variance(channels(), x.data(), mean_out.data(), variance_out.data());
			return;
		}

		ForwardT const pM(M);
		Quire<nbits, es> q;

		for(size_t c=0; c<num_features; c++) {
			// Mean
			q.clear();
			for(size_t n=0; n<batch; n++) {
				size_t const base = (n*num_features + c) * spatial;
				for(size_t k=0; k<spatial; k++)
					q += x[base+k];
			}
			mean_out[c] = to_posit(q);
			mean_out[c] /= pM;

			// Variance (biased). A second pass rather than E[x^2]-E[x]^2, because
			// the difference form can cancel catastrophically for large means.
			q.clear();
			for(size_t n=0; n<batch; n++) {
				size_t const base = (n*num_features + c) * spatial;
				for(size_t k=0; k<spatial; k++) {
					ForwardT const d = x[base+k] - mean_out[c];
					q += Quire_mul(d, d);
				}
			}
			variance_out[c] = to_posit(q);
			variance_out[c] /= pM;
		}
	}

	void normalize(StdTensor<ForwardT> const& x, StdTensor<ForwardT>& y,
				   StdTensor<ForwardT> const& mean_in, StdTensor<ForwardT> const& stddev_in) {
		if constexpr(has_vectors<ForwardT>) {
			vectorized::normalize(channels(), x.data(), mean_in.data(), stddev_in.data(), y.data());
			return;
		}

		for(size_t i=0, size=x.size(); i<size; i++) {
			size_t const c = channel_of(i);
			y[i] = (x[i] - mean_in[c]) / stddev_in[c];
		}
	}

	void update_running_stats(StdTensor<ForwardT> const& mean_in,
							  StdTensor<ForwardT> const& variance_in,
							  size_t const M) {
		ForwardT const mom(momentum);
		ForwardT const one_minus_mom = ForwardT(1) - mom;
		// PyTorch tracks running_var with the unbiased variance (Bessel
		// correction M/(M-1)) but normalizes with the biased one during training.
		// Without that distinction the eval() path drifts systematically away
		// from PyTorch.
		ForwardT const bessel = (M > 1) ? ForwardT(double(M) / double(M-1)) : ForwardT(1);

		for(size_t c=0; c<num_features; c++) {
			running_mean[c] = fma(running_mean[c], one_minus_mom, ForwardT(mean_in[c]*mom));
			running_variance[c] = fma(running_variance[c], one_minus_mom, ForwardT(variance_in[c]*bessel*mom));
		}
	}

	void channel_sums(StdTensor<BackwardT> const& delta,
					  StdTensor<BackwardT>& sum_delta,
					  StdTensor<BackwardT>& sum_delta_xnorm) {
		constexpr unsigned nbits = BackwardT::nbits;
		constexpr unsigned es    = BackwardT::es;

		if constexpr(has_vectors<BackwardT>) {
			vectorized::channel_sums(channels(), delta.data(), x_norm.data(), sum_delta.data(), sum_delta_xnorm.data());
			return;
		}

		Quire<nbits, es> q_sum, q_dot;

		for(size_t c=0; c<num_features; c++) {
			q_sum.clear();
			q_dot.clear();
			for(size_t n=0; n<batch; n++) {
				size_t const base = (n*num_features + c) * spatial;
				for(size_t k=0; k<spatial; k++) {
					q_sum += delta[base+k];
					q_dot += Quire_mul(delta[base+k], x_norm[base+k]);
				}
			}
			sum_delta[c] = to_posit(q_sum);
			sum_delta_xnorm[c] = to_posit(q_dot);
		}
	}

	void accumulate_gradients(StdTensor<BackwardT> const& sum_delta,
							  StdTensor<BackwardT> const& sum_delta_xnorm) {
#ifdef POSITNN_CONV2D_GRADIENT_SUM
		size_t constexpr samples = 1;
#else
		size_t const samples = batch;
#endif
		for(size_t c=0; c<num_features; c++) {
			OptimizerT beta_c(sum_delta[c]), gamma_c(sum_delta_xnorm[c]);
			if(samples > 1) {
				beta_c /= samples;
				gamma_c /= samples;
			}
			beta_gradient[c]  += beta_c;
			gamma_gradient[c] += gamma_c;
		}
	}

	size_t const num_features;
	double eps;
	double momentum;
	bool affine;
	bool track_running_stats;

	MixedTensor<OptimizerT, ForwardT, BackwardT> gamma;
	MixedTensor<OptimizerT, ForwardT, BackwardT> beta;
	StdTensor<OptimizerT> gamma_gradient;
	StdTensor<OptimizerT> beta_gradient;

	StdTensor<ForwardT> running_mean;
	StdTensor<ForwardT> running_variance;

	// Intermediate values from the forward pass that the backward pass needs
	StdTensor<ForwardT>  mean;
	StdTensor<ForwardT>  stddev;
	StdTensor<BackwardT> x_norm;

	bool wide = false;							// see wide_channels()
	std::vector<OptimizerT> wide_mean;
	std::vector<OptimizerT> wide_variance;
	std::vector<double> wide_deviation;

	size_t batch   = 0;
	size_t spatial = 0;
};

#endif /* BATCHNORM2D_HPP */
