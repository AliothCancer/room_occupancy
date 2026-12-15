
#ifndef RO_CSV_SER
#define RO_CSV_SER

#include <algorithm>
#include <array>
#include <cassert>
#include <charconv>
#include <cmath>
#include <cstddef>

#include "local_utils.hpp"
#include <cstdint>
#include <format>
#include <limits>
#include <ranges>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

inline constexpr std::array<std::string_view, 19> CSV_HEADERS{
    "Date",
    "Time",
    "S1_Temp",
    "S2_Temp",
    "S3_Temp",
    "S4_Temp",
    "S1_Light",
    "S2_Light",
    "S3_Light",
    "S4_Light",
    "S1_Sound",
    "S2_Sound",
    "S3_Sound",
    "S4_Sound",
    "S5_CO2",
    "S5_CO2_Slope",
    "S6_PIR",
    "S7_PIR",
    "Room_Occupancy_Count",
};

enum class ParsedDiscreteLevel : std::uint8_t {
  NaN, // this is the default value and must represents parse failure
  Zero,
  One,
  Two,
  Three,
};

class UciDataCsvRecord {
public:
  static constexpr char SEP = ',';

  // Stores all the errors of a specific csv record
  std::size_t row_number;
  std::vector<std::string> fields_errors;

  // IMPORTANT! Do not touch the order, it's 1 to 1 with the expected csv header
  //
  // CSV SCHEMA
  std::string Date;
  std::string Time;
  double S1_Temp;
  double S2_Temp;
  double S3_Temp;
  double S4_Temp;
  double S1_Light;
  double S2_Light;
  double S3_Light;
  double S4_Light;
  double S1_Sound;
  double S2_Sound;
  double S3_Sound;
  double S4_Sound;
  double S5_CO2;
  double S5_CO2_Slope;
  double S6_PIR;
  double S7_PIR;
  double Room_Occupancy_Count;

  /**
   * @brief build an Uci record
   */
  UciDataCsvRecord(std::size_t row_,
                   std::string &&line) // accept only move of line
      : row_number(row_) {

    auto comma_split = std::views::split(line, SEP);
    auto comma_iterator = comma_split.begin();

    auto if_err_log = [&](bool predicate, std::string_view msg) {
      if (predicate) {
        fields_errors.emplace_back(msg);
      }
    };

    auto next = [&]() {
      // assert(comma_iterator != comma_split.end());
      auto sub = *comma_iterator++;
      return std::string_view(sub);
    };

    Date = str_utils::trim_sv(next());
    if_err_log(Date.empty(), "field `Date` is empty");

    Time = str_utils::trim_sv(next());
    if_err_log(Time.empty(), "field `Time` is empty");

    auto parse_double_or_log = [&](std::string_view raw_field) -> double {
      auto trimmed = str_utils::trim_sv(raw_field);
      if (trimmed.empty()) {
        if_err_log(true, "got an empty field instead of a double");
        return std::numeric_limits<double>::quiet_NaN();
      }

      double parsed = std::numeric_limits<double>::quiet_NaN();
      const auto [ptr, ec] = std::from_chars(
          trimmed.data(), trimmed.data() + trimmed.size(), parsed);

      bool ok = (ec == std::errc{}) &&
                (ptr == trimmed.data() + trimmed.size()) &&
                std::isfinite(parsed);

      if_err_log(!ok, std::format("invalid double value '{}'", trimmed));
      return parsed;
    };

    S1_Temp = parse_double_or_log(next());
    S2_Temp = parse_double_or_log(next());
    S3_Temp = parse_double_or_log(next());
    S4_Temp = parse_double_or_log(next());
    S1_Light = parse_double_or_log(next());
    S2_Light = parse_double_or_log(next());
    S3_Light = parse_double_or_log(next());
    S4_Light = parse_double_or_log(next());
    S1_Sound = parse_double_or_log(next());
    S2_Sound = parse_double_or_log(next());
    S3_Sound = parse_double_or_log(next());
    S4_Sound = parse_double_or_log(next());
    S5_CO2 = parse_double_or_log(next());
    S5_CO2_Slope = parse_double_or_log(next());
    S6_PIR = parse_double_or_log(next());
    S7_PIR = parse_double_or_log(next());
    Room_Occupancy_Count = parse_double_or_log(next());
  }

  template <uint32_t LEN>
  static bool
  headers_matches(std::array<std::string_view, LEN> expected_headers,
                  std::string &&raw_headers) {
    return std::ranges::equal(expected_headers,
                              raw_headers | std::views::split(SEP) |
                                  std::views::transform([](auto &&raw_field) {
                                    return str_utils::trim_sv(std::string_view(
                                        raw_field)); // if version < cpp23
                                  }));
  }

  [[nodiscard]] bool any_error() const { return !fields_errors.empty(); }
};

#endif
