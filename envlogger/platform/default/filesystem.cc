// Copyright 2026 DeepMind Technologies Limited..
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <cstdint>
#include <filesystem>  // NOLINT(build/c++17)
#include <string>
#include <system_error>  // NOLINT(build/c++11)
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"

namespace envlogger {
namespace file {

std::string JoinPath(absl::string_view dirname, absl::string_view basename) {
  return std::filesystem::path(dirname) / basename;
}

absl::Status CreateDir(absl::string_view path) {
  if (!std::filesystem::create_directory(path)) {
    return absl::InternalError(
        absl::StrCat("Unable to create directory ", path));
  }
  return absl::OkStatus();
}

absl::StatusOr<std::vector<std::string>> GetSubdirectories(
    absl::string_view path, absl::string_view sentinel) {
  std::error_code ec;
  std::filesystem::directory_iterator it(path, ec);
  if (ec) {
    if (ec == std::errc::no_such_file_or_directory) {
      return std::vector<std::string>{};
    }
    return absl::InternalError(
        absl::StrCat("Failed to open directory ", path, ": ", ec.message()));
  }
  std::vector<std::string> subdirs;
  for (const std::filesystem::directory_iterator end; it != end;
       it.increment(ec)) {
    std::error_code entry_ec;
    if (!it->is_directory(entry_ec)) {
      if (entry_ec && entry_ec != std::errc::no_such_file_or_directory &&
          entry_ec != std::errc::not_a_directory) {
        return absl::InternalError(absl::StrCat("Failed to inspect entry ",
                                                it->path().string(), ": ",
                                                entry_ec.message()));
      }
      continue;
    }
    if (!sentinel.empty()) {
      const auto sentinel_path = it->path() / sentinel;
      const bool has_sentinel =
          std::filesystem::exists(sentinel_path, entry_ec);
      if (entry_ec) {
        return absl::InternalError(absl::StrCat("Failed to stat path ",
                                                sentinel_path.string(), ": ",
                                                entry_ec.message()));
      }
      if (!has_sentinel) {
        continue;
      }
    }
    subdirs.push_back(it->path());
  }
  if (ec) {
    return absl::InternalError(
        absl::StrCat("Failed to iterate directory ", path, ": ", ec.message()));
  }
  return subdirs;
}

absl::Status RecursivelyDelete(absl::string_view path) {
  if (!std::filesystem::remove_all(path)) {
    return absl::InternalError(
        absl::StrCat("Unable to recursively delete directory ", path));
  }
  return absl::OkStatus();
}

absl::StatusOr<int64_t> GetSize(absl::string_view path) {
  std::error_code ec;
  const std::uintmax_t size = std::filesystem::file_size(path, ec);
  if (ec) {
    return absl::NotFoundError(absl::StrCat("Could not find file ", path));
  }
  return static_cast<int64_t>(size);
}

}  // namespace file
}  // namespace envlogger
