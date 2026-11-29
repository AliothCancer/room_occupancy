#ifndef RO_DATAFRAME
#define RO_DATAFRAME

#include "csv_deserialization.hpp"
#include "matrix.hpp"
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

enum class DiscreteLevel : std::uint8_t {
  Zero,
  One,
  Two,
  Three,
};

/// Produced by a `DiscreteLevel` type
enum class BinaryLevel : std::uint8_t {
  Zero,
  One,
};

template <std::size_t ROWS, std::size_t COLS> struct UciDataFrame {

  /// Row id
  std::vector<size_t> id;

  std::vector<std::string> columns;

  Matrix<ROWS, COLS, double> data;

  std::vector<std::vector<std::string>> metadata_columns;
  std::vector<std::vector<std::vector<std::string>>> metadata;

  UciDataFrame(std::string &&path) {
    // Explicit path should be substituted with an env variable
    std::ifstream csv_file(path);

    std::size_t row_number = 0;
    std::string line;
    std::getline(csv_file, line);

    assert(UciDataCsvRecord::headers_matches(
        {"Time", "Data"}, std::move(line))); // NOLINT(misc-static-assert)

    while (std::getline(csv_file, line)) {
      UciDataCsvRecord record(row_number, std::move(line));
      row_number++;
      if (record.any_error()) {
        for (const auto &log : record.fields_errors) {
          std::cout << log << '\n';
        }
      } else {
      }
    }
  }

  /// assumes row index/number is correct and cannot be overridden
  void assign_record(const UciDataCsvRecord &&record);
};

#endif
