#ifndef RO_DATAFRAME
#define RO_DATAFRAME

#include "csv_deserialization.hpp"
#include "local_utils.hpp"
#include "matrix.hpp"
#include <array>
#include <cassert>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <utility>
#include <vector>
#include <format>
#include <stdexcept>

template <std::uint64_t ROWS> struct UciDataFrame {

  /// Rows id
  std::vector<std::uint64_t> id;

  std::vector<std::string> columns;

  std::vector<Matrix<double>> batches_of_features;
  std::vector<Matrix<double>> batches_of_output;

  std::vector<std::vector<std::string>> metadata_columns;
  std::vector<std::vector<std::vector<std::string>>> metadata;

  UciDataFrame(const std::string &path, uint64_t batch_dim) {
    // Explicit path should be substituted with an env variable
    std::ifstream csv_file(path);
    if (!csv_file) {
      throw std::runtime_error(std::format("cannot open file '{}'", path));
    }

    std::string line;
    if (!std::getline(csv_file, line)) {
      throw std::runtime_error("csv file is empty, header is missing");
    }

    if (!UciDataCsvRecord::headers_matches<19>(CSV_HEADERS, std::move(line))) {
      throw std::runtime_error(
          "csv header does not match the expected 19 columns");
    }
        columns.assign(CSV_HEADERS.begin(), CSV_HEADERS.end());

    // count starts from 2 because of headers
    std::uint64_t row_number = 2;

    std::vector<double> features_batch;
    std::vector<double> output_batch;

    uint64_t features_batch_len = batch_dim * 16;
    uint64_t output_batch_len = batch_dim * 2;

    features_batch.reserve(features_batch_len);
    output_batch.reserve(output_batch_len);

    while (std::getline(csv_file, line)) {
      UciDataCsvRecord record(row_number, std::move(line));
      row_number++;

      if (record.any_error()) {
        std::string msg =
            std::format("dataset is not valid, row {}:", record.row_number);
        for (const auto &log : record.fields_errors) {
          msg += "\n  - ";
          msg += log;
        }
        throw std::runtime_error(msg);
      }

      assert(features_batch.size() <= features_batch_len);
      assert(output_batch.size() <= output_batch_len);



      const std::array<double, 16> rec_features = {
          record.S1_Temp,  record.S2_Temp,      record.S3_Temp,
          record.S4_Temp,  record.S1_Light,     record.S2_Light,
          record.S3_Light, record.S4_Light,     record.S1_Sound,
          record.S2_Sound, record.S3_Sound,     record.S4_Sound,
          record.S5_CO2,   record.S5_CO2_Slope, record.S6_PIR,
          record.S7_PIR,
      };
      for (auto feat : rec_features) {
        features_batch.push_back(feat);
      }

      switch (static_cast<uint64_t>(record.Room_Occupancy_Count)) {
      case 0:
        output_batch.push_back(1.0);
        output_batch.push_back(0.0);
        break;
      case 1:
      case 2:
      case 3:
        output_batch.push_back(0.0);
        output_batch.push_back(1.0);
        break;
      default:
        throw std::invalid_argument(std::format(
            "got `record.Room_Occupancy_Count` value {} which is not valid",
            record.Room_Occupancy_Count));
      };

      if (features_batch.size() == features_batch_len) {
        batches_of_features.emplace_back(Shape{.rows = batch_dim, .cols = 16},
                                         std::move(features_batch));
        features_batch.clear();
        features_batch.reserve(features_batch_len);
      }
      if (output_batch.size() == output_batch_len) {
        batches_of_output.emplace_back(Shape{.rows = batch_dim, .cols = 2},
                                       std::move(output_batch));
        output_batch.clear();
        output_batch.reserve(output_batch_len);
      }
    }

    // discard the remaining batch elements if the dataset does not fit
    // exactly the batching division
    if (!features_batch.empty()) {
      std::cout << "WARNING: " << features_batch.size() / 16
                << " records have been discarded due to batch size of "
                << batch_dim << "\n";
    }
  }
};

#endif
