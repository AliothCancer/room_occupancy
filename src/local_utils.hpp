#ifndef RO_LOCAL_UTILS
#define RO_LOCAL_UTILS

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <string>
#include <string_view>

#include <format>
#include <stdexcept>
#include <utility>

namespace str_utils {

inline constexpr std::string_view WHITESPACES = " \n\t\r";

inline std::string_view trim_sv(std::string_view st_view) {

  auto first = st_view.find_first_not_of(WHITESPACES);

  // Look for the sentinel value for the first find
  // if not equal to npos then at least one NON-whitespace exists
  if (first == std::string_view::npos) {
    return {};
  }
  // So this is safe, at minimum will coincide to the first
  auto last = st_view.find_last_not_of(WHITESPACES);

  // here plus 1 allow to select at least one NWspace
  return st_view.substr(first, last - first + 1);
}

// Trim from the start (in place)
inline void ltrim(std::string &s) {
  s.erase(s.begin(), std::find_if(s.begin(), s.end(), [](unsigned char ch) {
            return !std::isspace(ch);
          }));
}

// Trim from the end (in place)
inline void rtrim(std::string &s) {
  s.erase(std::find_if(s.rbegin(), s.rend(),
                       [](unsigned char ch) { return !std::isspace(ch); })
              .base(),
          s.end());
}

// Trim from both ends (in place)
inline void trim(std::string &s) {
  rtrim(s);
  ltrim(s);
}

} // namespace str_utils

[[noreturn]] inline void throw_out_of_range(const char *axis, std::int64_t got,
                                            std::uint64_t len) {
  throw std::out_of_range(std::format(
      "{} index out of range: expected 0..{}, got {}", axis, len, got));
}

struct MatIndex {
  const std::int64_t row;
  const std::int64_t col;

  static MatIndex ROW(int64_t i){
      return MatIndex{.row=i, .col=0};
  }
};
struct MatBounds {
  const std::uint64_t rows;
  const std::uint64_t cols;
};

inline void check_bounds(MatIndex ind, MatBounds bounds) {
  if (ind.row < 0 || std::cmp_greater_equal(ind.row, bounds.rows)) {
    throw_out_of_range("row", ind.row, bounds.rows);
  }
  if (ind.col < 0 || std::cmp_greater_equal(ind.col, bounds.cols)) {
    throw_out_of_range("col", ind.col, bounds.cols);
  }
}
#endif
