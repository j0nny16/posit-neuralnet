#ifndef UTILS_HPP
#define UTILS_HPP

// General headers
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <universal/number/posit/posit.hpp>
#include <vector>
#include <iterator>

// Namespaces
using namespace sw::universal;

template <typename T>
std::ostream& operator<<(std::ostream& out, const std::vector<T>& v) {
	if(v.size()!=0){
		std::copy(v.begin(), v.end()-1, std::ostream_iterator<T>(out, " "));
		out << v.back();
	}
	return out;
}

template <typename T>
void write_vector(std::ostream& out, const std::vector<T>& vec) {
	typename std::vector<T>::size_type size = vec.size();
	out.write((char*)&size, sizeof(size));
	out.write((char*)vec.data(), size*sizeof(T));
}

template <typename T>
void read_vector(std::istream& in, std::vector<T>& vec) {
	typename std::vector<T>::size_type size;
	in.read((char*)&size, sizeof(size));
	vec.resize(size);
	in.read((char*)vec.data(), size*sizeof(T));
}

/*
template <unsigned nbits>
void write_bitset(std::ostream out, std::bitset<nbits> b){
	if(nbits<=8) {
		uint8_t bytes1 = (uint8_t) b.to_ulong();
		out.write((char*)&bytes1, sizeof(bytes1));
	}
	else if(nbits<=16) {
		uint16_t bytes2 = (uint16_t) b.to_ulong();
		out.write((char*)&bytes2, sizeof(bytes2));
	}
	else if(nbits<=32) {
		uint32_t bytes4 = (uint32_t) b.to_ulong();
		out.write((char*)&bytes4, sizeof(bytes4));
	}
	else if(nbits<=64) {
		uint64_t bytes8 = (uint64_t) b.to_ullong();
		out.write((char*)&bytes8, sizeof(bytes8));
	}
	else
		throw std::invalid_argument( "Bitset has more than 64 bits. Cannot convert to integer." );
}
*/

template <typename Posit, typename PositFile>
void write_posit(std::ostream& out, const Posit& p){
	using byte = unsigned char;
	constexpr size_t nbits = PositFile::nbits;
	static_assert(nbits <= 64, "write_posit: the encoding has more than 64 bits");
	
	unsigned long long const encoding = PositFile(p).encoding();

	for(size_t n=0; n<nbits; n+=8){
		byte one_byte {0};

		for(uint8_t i=0; i<8; i++){
			one_byte <<= 1;
			if(n+i<nbits && (encoding>>(n+i) & 1))
				one_byte |= 0b1; 
		}

		out.write((char *)&one_byte, 1);
	}
}

template <typename Posit, typename PositFile>
void read_posit(std::istream& in, Posit& p){
	using byte = unsigned char;
	constexpr size_t nbits = PositFile::nbits;
	static_assert(nbits <= 64, "read_posit: the encoding has more than 64 bits");

	unsigned long long encoding = 0;
	PositFile aux;

	for(size_t n=0; n<nbits; n+=8){
		byte one_byte;
		in.read((char *)&one_byte, 1);

		byte mask = 0b10000000;

		for(uint8_t i=0; i<8; i++){
			if(n+i<nbits && (one_byte & mask))
				encoding |= 1ull << (n+i);
			mask>>=1;
		}
	}

	aux.setbits(encoding);
	p = aux;
}

// TODO: save posit nbits and es

template <typename Posit, typename PositFile>
void write_vector_posit(std::ostream& out, const std::vector<Posit>& vec) {
	size_t const size = vec.size();
	out.write((char*)&size, sizeof(size));

	for(Posit const& elem : vec) {
		write_posit<Posit, PositFile>(out, elem);
	}
}

template <typename Posit, typename PositFile>
void read_vector_posit(std::istream& in, std::vector<Posit>& vec) {
	size_t size;
	in.read((char*)&size, sizeof(size));
	vec.resize(size);

	for(size_t i=0; i<size; i++){
		read_posit<Posit, PositFile>(in, vec[i]);
	}
}

template <unsigned nbits, unsigned es>
inline posit<nbits, es> sigmoid_approx(posit<nbits, es> p) {
	if(p.isnar())		// the shift would make 0 of it
		return p;

	p.setbits((p.encoding() ^ (1ull << (nbits-1))) >> 2);
	return p;
}

// exp(p) = 1/sigmoid(-p) - 1, for es = 0. Only good between -2 and 2
template <unsigned nbits, unsigned es>
inline posit<nbits, es> exp_approx(posit<nbits, es> p) {
	if(p.isnar())
		return p;

	// The approximated sigmoid reaches 0 for large negative numbers: exp() is too large then, not NaR
	posit<nbits, es> const s = sigmoid_approx(-p);
	if(s.iszero())
		return posit<nbits, es>(SpecificValue::maxpos);
	return 1/s - 1;
}

template <unsigned nbits, unsigned es>
inline posit<nbits, es> tanh_approx(posit<nbits, es> p) {
	return 2*sigmoid_approx(2*p)-1;
}

template<unsigned nbits, unsigned es>
posit<nbits, es> round_pow2(const posit<nbits, es>& number) {
	// If it's already a power of 2
	if(number.ispowerof2())
		return number;

	// Size of the fraction in the encoding: what sign, regime and exponent leave
	unsigned long long const mask = ~0ull >> (64-nbits);
	unsigned long long const sign_bit = 1ull << (nbits-1);
	unsigned long long raw = number.encoding();
	bool const s = raw & sign_bit;
	unsigned long long const magnitude = (s ? 0-raw : raw) & mask;
	bool const ones = magnitude & (sign_bit>>1);
	int regime_bits = 0;
	for(int i=int(nbits)-2; i>=0 && bool(magnitude>>i & 1)==ones; i--)
		regime_bits++;
	int const nrFracBits = int(nbits) - 2 - regime_bits - int(es);
	if(nrFracBits <= 0)
		return number;

	bool const greaterHalf = s ^ bool(magnitude>>(nrFracBits-1) & 1);
	unsigned long long const fraction_mask = (1ull << nrFracBits) - 1;

	// Round down, or up
	if(!greaterHalf)
		raw &= ~fraction_mask;
	else
		raw = ((raw | fraction_mask) + 1) & mask;

	posit<nbits, es> result;
	result.setbits(raw);

	return result;
}

// FAM (corrected): fused add-multiply: (a + b) * c
//
// The sum is cut to fbits+4 bits, the last of which tells whether anything was lost, and only then
// multiplied. So the result is one of the two posits next to the exact value, but not always the nearest:
// that one is sw::universal::fam(a, b, c). This function keeps the results that PositNN always had.
template<unsigned nbits, unsigned es>
posit<nbits, es> fam_corrected(const posit<nbits, es>& a, const posit<nbits, es>& b, const posit<nbits, es>& c) {
	constexpr int fbits = int(nbits) - 3 - int(es);
	static_assert(nbits <= 32 && fbits >= 0, "fam_corrected: unsupported posit configuration");

	posit<nbits, es> result(0);
	if(c.iszero())
		return result;
	if(a.iszero() && b.iszero())
		return c.isnar() ? c : result;
	if(a.isnar() || b.isnar()) {
		result.setnar();
		return result;
	}

	// A significand of fbits+1 bits and its scale. A single zero counts as minpos, as it always did here
	struct Operand {
		bool negative;
		int scale;
		long long significand;
	};
	auto decode = [](posit<nbits, es> const& p) {
		Operand x{false, -(int(nbits)-2)*(1<<es), 1ll<<fbits};
		if(!p.iszero()) {
			double const v = double(p);
			x.negative = v < 0;
			x.scale = std::ilogb(v);
			x.significand = (long long)(std::ldexp(std::fabs(v), fbits-x.scale));
		}
		return x;
	};
	Operand const x = decode(a), y = decode(b);
	int const scale = std::max(x.scale, y.scale);

	// Three more bits below the larger operand
	auto align = [scale](Operand const& p) {
		int const shift = scale - p.scale;
		long long const wide = p.significand << 3;
		if(shift >= fbits+3)
			return 1ll;
		return (wide >> shift) | (long long)((wide & ((1ll<<shift)-1)) != 0);
	};
	long long const sum = (x.negative ? -align(x) : align(x)) + (y.negative ? -align(y) : align(y));
	if(sum == 0)
		return result;
	if(c.isnar()) {
		result.setnar();
		return result;
	}

	// The product has at most 2*fbits+6 bits, and a long double 64
	return posit<nbits, es>(std::ldexp((long double)(sum) * (long double)(c), scale-fbits-3));
}

#endif /* UTILS_HPP */
