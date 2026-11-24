#ifndef RO_LOCAL_UTILS
#define RO_LOCAL_UTILS

#include <algorithm>
#include <cctype>
#include <string>
#include <string_view>

namespace str_utils {

inline constexpr std::string_view WHITESPACES = " \n\t\r";

inline std::string_view trim_sv(std::string_view sv) {

  auto s = sv.find_first_not_of(WHITESPACES);

  // Look for the sentinel value for the first find
  // if not equal to npos then at least one NON-whitespace exists
  if (s == std::string_view::npos) {
    return {};
  }
  // So this is safe, at minimum will coincide to the first
  auto e = sv.find_last_not_of(WHITESPACES);

  // here plus 1 allow to select at least one NWspace
  return sv.substr(s, e - s + 1);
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
#endif
