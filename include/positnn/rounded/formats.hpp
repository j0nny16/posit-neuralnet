#ifndef ROUNDED_FORMATS_HPP
#define ROUNDED_FORMATS_HPP

// Rounds arrays of floats to narrow formats and back: the formats of OCP MX, NVFP4 of NVIDIA, and posits of up to
// 16 bits, all of them with or without a scale for every block. This is an emulation: it shows what a format does to a
// network, not how fast it is. Everything goes through the same code, so that only the formats differ.
//
// Names of formats (see parse_format):
//   float32                    not rounded
//   mxfp8 mxfp8e5              E4M3, E5M2, with a power of two as the scale of every 32 numbers (E8M0)
//   mxfp6 mxfp6e2              E3M2, E2M3, the same
//   mxfp4                      E2M1, the same
//   mxfp8a mxfp4a ...          ... with the scale doubled if the largest number would not fit otherwise (expAdj in OCP MX 1.1)
//   nvfp4                      E2M1, with a scale in E4M3 for every 16 numbers and one for the tensor
//   posit8_1                   posit<8,1> without a scale
//   posit8_1t                  ... with one scale for the tensor, a power of two: the root of the mean square becomes about 0.6
//   posit4_0m  posit4_0m1      ... with scales like MX: the largest number of a block lands in [2^1, 2^2)
//   posit4_0n  posit4_0n2      ... with scales like NVFP4: the largest number of a block becomes 2
//   ...z                       ... and tiny numbers may round to 0, which posits never do otherwise. Up to 8 bits
//   bposit16_2  bposit16_2t    a posit whose regime has at most 6 bits, see bounded.hpp, with the same scales
//   bposit8_2r3                ... at most 3 bits
// Any other format: add_format(name, bits, function that rounds one float), then its name works like those above

// General headers
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

// Custom headers
#include "../utils/parallel.hpp"
#include "bounded.hpp"

namespace rounded {

inline uint32_t bits_of(float const x) { uint32_t u; std::memcpy(&u, &x, sizeof(u)); return u; }
inline float float_of(uint32_t const u) { float x; std::memcpy(&x, &u, sizeof(x)); return x; }

// The positive numbers of a format, and what every positive float rounds to. All numbers of these formats and all
// limits between them have at most 7 bits behind the leading one, so the upper half of a float, and whether anything
// is left below it, tell where it belongs
class Elements {
public:
	static constexpr size_t entries = 65536;

	static size_t index(float const magnitude) {
		uint32_t const u = bits_of(magnitude);
		return (u>>16)<<1 | ((u & 0xFFFF)!=0);
	}

	// values: ascending. limits[i]: between values[i] and the one below it, for i=0 between it and 0. The number
	// values[i] has the encoding i+1, and what lies on a limit goes to the even one. What is too large becomes the largest
	Elements(std::vector<double> const& values, std::vector<double> const& limits, bool const never_zero) :
		nearest(entries), below(entries), above(entries), largest(float(values.back())), smallest(float(values.front()))
	{
		for(double const x : values) check(x);
		for(double const x : limits) check(x);

		for(size_t i=0; i<entries; i++) {
			double const x = float_of(uint32_t(i>>1)<<16 | uint32_t(i&1));
			if(!(x<=double(largest))) {			// infinities as well. NaN never gets here
				nearest[i] = below[i] = above[i] = largest;
				continue;
			}
			size_t code = size_t(std::upper_bound(limits.begin(), limits.end(), x) - limits.begin());
			if(code>0 && limits[code-1]==x && code%2==1)
				code--;
			if(never_zero && x>0 && code==0)
				code = 1;
			nearest[i] = (code==0) ? 0 : float(values[code-1]);

			size_t const upper = size_t(std::lower_bound(values.begin(), values.end(), x) - values.begin());
			above[i] = (x==0) ? 0 : float(values[upper]);
			below[i] = (above[i]==x) ? above[i] : (upper==0) ? 0 : float(values[upper-1]);
		}
	}

	float round(float const x) const { return std::copysign(nearest[index(std::fabs(x))], x); }

	// Rounds up or down at random, so that the mean is right. chance: in [0, 1)
	float round(float const x, float const chance) const {
		float const a = std::fabs(x);
		size_t const i = index(a);
		float const low = below[i], high = above[i];
		return std::copysign((a-low > chance*(high-low)) ? high : low, x);
	}

	std::vector<float> nearest, below, above;
	float largest, smallest;

private:
	static void check(double const x) {
		if(double(float_of(bits_of(float(x)) & 0xFFFF0000u))!=x)
			throw std::logic_error("[rounded::Elements] a number with too many digits for the table");
	}
};

// A binary float with subnormal numbers. largest: E4M3 and E5M2 keep encodings for NaN
inline Elements float_elements(int const exponent_bits, int const fraction_bits, double const largest) {
	int const bias = (1<<(exponent_bits-1)) - 1, steps = 1<<fraction_bits;
	std::vector<double> values, limits;
	for(int code=1; code<(steps<<exponent_bits); code++) {
		int const e = code>>fraction_bits, f = code%steps;
		double const x = (e==0) ? std::ldexp(double(f)/steps, 1-bias) : std::ldexp(1+double(f)/steps, e-bias);
		if(x>largest)
			break;
		limits.push_back(((values.empty() ? 0 : values.back()) + x) / 2);
		values.push_back(x);
	}
	return Elements(values, limits, false);
}

// The value of a positive encoding
inline double posit_value(int const nbits, int const es, unsigned const code) {
	int at = nbits-2;
	bool const first = code>>at & 1;
	int run = 0;
	while(at>=0 && bool(code>>at & 1)==first) { run++; at--; }
	at--;									// the bit that ends the regime
	int exponent = (first ? run-1 : -run) * (1<<es);
	for(int i=es-1; i>=0; i--, at--)
		if(at>=0 && (code>>at & 1))
			exponent += 1<<i;
	double value = 1;
	for(double weight=0.5; at>=0; at--, weight/=2)
		if(code>>at & 1)
			value += weight;
	return std::ldexp(value, exponent);
}

// Posits round at the encodings of the posit with one more bit. zero: tiny numbers may become 0
inline Elements posit_elements(int const nbits, int const es, bool const zero) {
	std::vector<double> values, limits;
	for(unsigned code=1; code<(1u<<(nbits-1)); code++) {
		values.push_back(posit_value(nbits, es, code));
		limits.push_back((code==1) ? values[0]/2 : posit_value(nbits+1, es, 2*code-1));
	}
	return Elements(values, limits, !zero);
}

enum class Scale {
	none,
	tensor,			// a power of two for the whole tensor
	power,			// a power of two for every block (E8M0)
	fraction		// a number in E4M3 for every block, and a float for the whole tensor
};

struct Format {
	std::string name = "float32";
	std::shared_ptr<Elements const> elements;
	std::function<float(float)> rounding;			// instead of elements, for formats that are too long for a table
	int bits = 32;
	Scale scale = Scale::none;
	size_t block = 32;
	int top = 0;									// power: exponent of the largest number of a block after scaling
	float too_large = INFINITY;						// power: from here on the scale is doubled
	float target = 1;								// fraction: what the largest number of a block becomes. tensor: the root of the mean square

	bool exact() const { return elements==nullptr && !rounding; }
};

inline Elements const& scales_e4m3() {
	static Elements const e = float_elements(4, 3, 448);
	return e;
}

inline std::map<std::string, Format>& known_formats() {
	static std::map<std::string, Format> known;
	return known;
}

// rounding: gets finite numbers, and may be called by several threads
inline void add_format(std::string const& name, int const bits, std::function<float(float)> rounding) {
	Format f;
	f.name = name;
	f.bits = bits;
	f.rounding = std::move(rounding);
	known_formats()[name] = f;
}

inline Format parse_format(std::string const& name) {
	auto& known = known_formats();
	auto const found = known.find(name);
	if(found!=known.end())
		return found->second;

	Format f;
	f.name = name;
	auto const floats = [&](int const e, int const m, double const largest, Scale const scale, size_t const block) {
		f.elements = std::make_shared<Elements const>(float_elements(e, m, largest));
		f.bits = 1+e+m;
		f.scale = scale;
		f.block = block;
		f.top = std::ilogb(largest);
		f.target = float(largest);
	};

	if(name=="float32") { }
	else if(name.size()>5 && name.compare(0, 4, "mxfp")==0 && name.back()=='a') {
		f = parse_format(name.substr(0, name.size()-1));
		f.name = name;
		// What rounds to more than the largest number: half a step above it, or everything beyond that if the largest one is even
		std::vector<float> const& all = f.elements->nearest;
		float below = 0;
		for(size_t i=0; i<Elements::entries && all[i]<f.elements->largest; i++)
			below = all[i];
		float const middle = f.elements->largest + (f.elements->largest-below)/2;
		f.too_large = (name=="mxfp8a") ? std::nextafter(middle, INFINITY) : middle;
	}
	else if(name=="mxfp8")   floats(4, 3, 448, Scale::power, 32);
	else if(name=="mxfp8e5") floats(5, 2, 57344, Scale::power, 32);
	else if(name=="mxfp6")   floats(3, 2, 28, Scale::power, 32);
	else if(name=="mxfp6e2") floats(2, 3, 7.5, Scale::power, 32);
	else if(name=="mxfp4")   floats(2, 1, 6, Scale::power, 32);
	else if(name=="nvfp4")   floats(2, 1, 6, Scale::fraction, 16);
	else {
		bool const bounded = name[0]=='b';
		int nbits = 0, es = 0, used = 0, longest = 6;
		if(std::sscanf(name.c_str()+bounded, "posit%d_%d%n", &nbits, &es, &used)!=2 || nbits<3 || nbits>16 || es<0 || es>(bounded ? 5 : 3))
			throw std::invalid_argument("There is no format " + name);
		std::string rest = name.substr(size_t(used)+bounded);
		if(bounded && rest.size()>1 && rest[0]=='r') {
			longest = rest[1]-'0';
			rest.erase(0, 2);
		}
		if(bounded && (longest<2 || longest>nbits-2 || longest>9))
			throw std::invalid_argument("There is no format " + name);
		bool const zero = !rest.empty() && rest.back()=='z';
		if(zero)
			rest.pop_back();
		if(!bounded && nbits<=8)
			f.elements = std::make_shared<Elements const>(posit_elements(nbits, es, zero));
		else if(zero)
			throw std::invalid_argument("Only posits of up to 8 bits may round to 0, not " + name);
		else
			f.rounding = [p = BoundedPosit(nbits, bounded ? longest : nbits-1, es)](float const x) { return float(p.round(double(x))); };
		f.bits = nbits;
		if(!rest.empty()) {
			char const kind = rest[0];
			rest.erase(0, 1);
			size_t end = 0;
			double const number = rest.empty() ? (kind=='m' ? 1 : kind=='n' ? 2 : 0.6) : std::stod(rest, &end);
			if(end!=rest.size() || (kind!='t' && kind!='m' && kind!='n'))
				throw std::invalid_argument("There is no format " + name);
			f.scale = (kind=='t') ? Scale::tensor : (kind=='m') ? Scale::power : Scale::fraction;
			f.block = (kind=='n') ? 16 : 32;
			f.top = int(number);
			f.target = float(number);
		}
	}
	known[name] = f;
	return f;
}

// How many numbers and scales were rounded, to tell the bits that a number really takes
struct Count {
	double numbers = 0, scales = 0, bits = 0;

	void add(Format const& f, size_t const n, size_t const blocks) {
		numbers += double(n);
		if(f.scale==Scale::power || f.scale==Scale::fraction)
			scales += double(blocks);
		bits += double(n)*f.bits + ((f.scale==Scale::power || f.scale==Scale::fraction) ? 8.0*double(blocks) : 0);
	}
	double bits_per_number() const { return (numbers==0) ? 0 : bits/numbers; }
};

// A number in [0, 1) that depends on the key and the position only, so that threads do not matter
inline float chance(uint64_t const key, size_t const position) {
	uint64_t h = (key + uint64_t(position)) * 0x9E3779B97F4A7C15ull;
	h = (h ^ (h>>32)) * 0xD6E8FEB86659FD93ull;
	h ^= h>>32;
	return float(h>>40) * 0x1p-24f;
}

// NaN counts as the largest
inline float larger(float const a, float const b) { return (b>a || b!=b) ? b : a; }

// Rounds x to y, which may be the same array. The numbers are x[outer][n][inner], and a block takes numbers that follow
// each other along n, the direction in which a matrix product sums. key: 0 rounds to nearest, others at random
inline void round(Format const& f, size_t const outer, size_t const n, size_t const inner, float const* x, float* y,
		uint64_t const key=0, Count* const count=nullptr) {
	size_t const size = outer*n*inner;
	if(size==0)
		return;
	size_t const blocks = (n + f.block - 1) / f.block;
	if(count!=nullptr)
		count->add(f, size, outer*blocks*inner);
	if(f.exact()) {
		if(x!=y)
			std::copy(x, x+size, y);
		return;
	}
	if(key!=0 && f.elements==nullptr)
		throw std::invalid_argument("[rounded::round] " + f.name + " cannot be rounded at random");

	// What concerns the whole tensor. The sums are cut into fixed parts, so that threads do not matter
	float whole = 1;
	if(f.scale==Scale::tensor || f.scale==Scale::fraction) {
		size_t constexpr part = 16384;
		size_t const parts = (size+part-1) / part;
		std::vector<double> found(parts);
		bool const squares = f.scale==Scale::tensor;
		parallel_for(parts, [&](size_t const p) {
			double sum = 0;
			float most = 0;
			for(size_t i=p*part, end=std::min(size, i+part); i<end; i++) {
				if(squares) sum += double(x[i])*double(x[i]);
				else most = larger(most, std::fabs(x[i]));
			}
			found[p] = squares ? sum : double(most);
		});
		double all = 0;
		for(double const v : found)
			all = squares ? all+v : (v>all || v!=v) ? v : all;
		if(all==0) {
			std::fill(y, y+size, 0.0f);
			return;
		}
		if(!std::isfinite(all)) {
			std::fill(y, y+size, NAN);
			return;
		}
		whole = squares ? std::exp2(std::round(std::log2(float(std::sqrt(all/double(size)))/f.target)))
			: float(all) / (f.target*448);
	}

	// The number that a block, whose largest number is most, is multiplied with before rounding, and after it
	auto const scales = [&](float const most, float& before, float& after) {
		if(!std::isfinite(most))
			before = after = NAN;
		else if(f.scale==Scale::power) {
			int e = (most==0) ? 0 : std::clamp(std::ilogb(most) - f.top, -127, 127);
			if(e<127 && std::ldexp(most, -e)>=f.too_large)
				e++;
			before = std::ldexp(1.0f, -e);
			after = std::ldexp(1.0f, e);
		}
		else if(f.scale==Scale::fraction) {
			float s = scales_e4m3().round(most / f.target);		// most is divided by the scale of the tensor already
			if(s==0)
				s = scales_e4m3().smallest;
			before = 1/s;
			after = whole*s;
		}
		else {
			before = 1/whole;
			after = whole;
		}
	};
	bool const divide = f.scale==Scale::fraction;
	auto const one = [&](size_t const i, float const before, float const after) {
		float const v = (divide ? x[i]/whole : x[i]) * before;
		if(v!=v)
			return float(NAN);
		if(f.elements==nullptr)
			return after * f.rounding(v);
		return after * ((key==0) ? f.elements->round(v) : f.elements->round(v, chance(key<<40, i)));
	};

	if(f.scale==Scale::none || f.scale==Scale::tensor) {
		float before, after;
		scales(1, before, after);
		parallel_blocks(size, 8192, 64, [&](size_t const begin, size_t const end) {
			for(size_t i=begin; i<end; i++)
				y[i] = one(i, before, after);
		});
		return;
	}

	// Several blocks side by side, those of up to `width` neighbours along inner
	size_t constexpr width = 64;
	size_t const columns = (inner+width-1) / width, tasks = outer*blocks*columns;
	parallel_blocks(tasks, std::max<size_t>(1, 8192 / (f.block*std::min(inner, width))), 1, [&](size_t const begin, size_t const end) {
		float most[width], before[width], after[width];
		for(size_t task=begin; task<end; task++) {
			size_t const column = task%columns, b = task/columns%blocks, o = task/columns/blocks;
			size_t const left = column*width, w = std::min(width, inner-left);
			size_t const first = b*f.block, last = std::min(n, first+f.block);
			std::fill(most, most+w, 0.0f);
			for(size_t k=first; k<last; k++) {
				float const* const row = x + (o*n+k)*inner + left;
				for(size_t i=0; i<w; i++) {
					most[i] = larger(most[i], std::fabs(row[i]));
				}
			}
			for(size_t i=0; i<w; i++)
				scales(divide ? most[i]/whole : most[i], before[i], after[i]);
			for(size_t k=first; k<last; k++) {
				size_t const row = (o*n+k)*inner + left;
				for(size_t i=0; i<w; i++)
					y[row+i] = one(row+i, before[i], after[i]);
			}
		}
	});
}

} // namespace rounded

#endif /* ROUNDED_FORMATS_HPP */
