#ifndef ADAM_HPP
#define ADAM_HPP

#include "../layer/Parameter.hpp"
#include "../optimizer/Optimizer.hpp"
#include "../tensor/StdTensor.hpp"
#include "../tensor/matrix.hpp"      // fused()

using namespace sw::universal;

template <typename T>
struct AdamOptions {
    AdamOptions(double _learning_rate, double _beta_1=0.9, double _beta_2=0.999, double _eps=1e-8) :
        learning_rate(T(_learning_rate)),
        beta_1(T(_beta_1)),
        beta_2(T(_beta_2)),
        eps(T(_eps)),
        t(0)
    { }

    T learning_rate;
    T beta_1;
    T beta_2;
    T eps;
    size_t t;
};

template <typename T>
class Adam : public Optimizer<T> {
public:
    Adam(std::vector<Parameter<T>> parameters0, AdamOptions<T> options0) :
        Optimizer<T>(parameters0),
        _options(options0),
        _one_minus_beta1(T(1) - options0.beta_1),
        _one_minus_beta2(T(1) - options0.beta_2),
        _beta1_t(T(1)),
        _beta2_t(T(1)),
        _bias_corr1(T(1)),
        _bias_corr2(T(1))
    {
        for (auto const& p : this->_parameters) {
            _m.push_back(StdTensor<T>(p.weight.shape()));
            _v.push_back(StdTensor<T>(p.weight.shape()));
            _m.back().clear();
            _v.back().clear();
        }
    }

    void step(double loss_scale = 1.0) {
        // The bias correction only depends on t, so it is computed once per step
        // instead of once per parameter. beta^t is carried forward incrementally.
        _options.t++;
        _beta1_t *= _options.beta_1;
        _beta2_t *= _options.beta_2;
        T const one(1);
        _bias_corr1 = one / (one - _beta1_t);
        _bias_corr2 = one / (one - _beta2_t);

        Optimizer<T>::step(loss_scale);
    }

    AdamOptions<T>& options() { return _options; }

    std::vector<StdTensor<T>> const& moments_m() const { return _m; }
    std::vector<StdTensor<T>> const& moments_v() const { return _v; }

private:
    void update_parameter(Parameter<T>& p, size_t const i, double loss_scale = 1.0) override {
        StdTensor<T>& w = p.weight;
        StdTensor<T>& m = _m[i];
        StdTensor<T>& v = _v[i];

        // Undo the loss scaling on the gradient
        StdTensor<T> g = p.gradient;
        if (loss_scale != 1.0)
            g *= T(1.0 / loss_scale);

        // Moment updates via the quire, one rounding each
        fused(m, g, _options.beta_1, _one_minus_beta1);     // m = m*b1 + g*(1-b1)
        StdTensor<T> g2 = g * g;
        fused(v, g2, _options.beta_2, _one_minus_beta2);    // v = v*b2 + g2*(1-b2)

        // The weight update needs sqrt and division, so it stays element-wise
        // Each of the seven operations is rounded, and runs over parts of the arrays that stay in the cache
        parallel_blocks(w.size(), arrays::block / 4, 64, [&](size_t const begin, size_t const end) {
            size_t constexpr part = 1024;
            T step[part], scale[part];
            for (size_t j = begin; j < end; j += part) {
                size_t const n = std::min(part, end - j);
                arrays::binary_value<arrays::Multiply>(n, m.data() + j, _bias_corr1, step);     // m_hat
                arrays::binary_value<arrays::Multiply>(n, step, _options.learning_rate, step);
                arrays::binary_value<arrays::Multiply>(n, v.data() + j, _bias_corr2, scale);    // v_hat
                arrays::square_root(n, scale, scale);
                arrays::binary_value<arrays::Add>(n, scale, _options.eps, scale);
                arrays::binary<arrays::Divide>(n, step, scale, step);
                arrays::binary<arrays::Subtract>(n, w.data() + j, step, w.data() + j);
            }
        });

        p.update();
    }

    AdamOptions<T> _options;
    std::vector<StdTensor<T>> _m;
    std::vector<StdTensor<T>> _v;
    T _one_minus_beta1, _one_minus_beta2;
    T _beta1_t, _beta2_t;                   // beta^t
    T _bias_corr1, _bias_corr2;             // written by step(), read by update_parameter()
};

#endif /* ADAM_HPP */
