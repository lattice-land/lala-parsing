// Copyright 2026 Pierre Talbot

#ifndef LALA_PARSING_TESTS_GOLDEN_HPP
#define LALA_PARSING_TESTS_GOLDEN_HPP

#include <gtest/gtest.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>

/** Golden tests: the parsers' results are pinned in text files (`tests/golden/`), so that a change of behaviour shows as a difference.
 * To regenerate the files after an intended change, run the tests with the environment variable `LALA_UPDATE_GOLDEN` set, and review the diff. */

namespace golden {

/** What `print` writes on the standard output. */
template <class Print>
std::string captured_stdout(Print&& print) {
  ::testing::internal::CaptureStdout();
  print();
  fflush(stdout);
  return ::testing::internal::GetCapturedStdout();
}

/** The 64-bit FNV-1a hash of `s`, in hexadecimal: pins a large text without storing it. */
inline std::string digest(const std::string& s) {
  uint64_t h = 14695981039346656037ull;
  for(unsigned char c : s) {
    h ^= c;
    h *= 1099511628211ull;
  }
  char buf[17];
  snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(h));
  return buf;
}

/** A golden file: the expected text of each test case, by key, stored as a line `=== <key>` followed by the text.
 * Trailing newlines of the texts are not significant.
 * With `LALA_UPDATE_GOLDEN` set, the texts are recorded instead of checked, and the file is rewritten when the object is destroyed
 * (the entries that were not checked during this run are kept). */
class Golden {
  std::filesystem::path path;
  std::map<std::string, std::string> texts;
  bool update;

  static std::string trim(std::string s) {
    while(!s.empty() && s.back() == '\n') {
      s.pop_back();
    }
    return s;
  }

public:
  explicit Golden(const std::string& name):
    path(std::filesystem::path(LALA_PARSING_GOLDEN_DIR) / name),
    update(std::getenv("LALA_UPDATE_GOLDEN") != nullptr)
  {
    std::ifstream in(path);
    std::string line;
    std::string key;
    std::string text;
    bool in_entry = false;
    while(std::getline(in, line)) {
      if(line.starts_with("=== ")) {
        if(in_entry) {
          texts[key] = trim(text);
        }
        key = line.substr(4);
        text.clear();
        in_entry = true;
      }
      else if(in_entry) {
        text += line;
        text += '\n';
      }
    }
    if(in_entry) {
      texts[key] = trim(text);
    }
    if(!update && texts.empty()) {
      ADD_FAILURE() << "The golden file " << path << " is missing or empty (generate it with LALA_UPDATE_GOLDEN=1).";
    }
  }

  Golden(const Golden&) = delete;
  Golden& operator=(const Golden&) = delete;

  bool contains(const std::string& key) const {
    return texts.contains(key);
  }

  /** Check that `text` is the expected text of `key`, or record it. */
  void check(const std::string& key, const std::string& text) {
    if(update) {
      texts[key] = trim(text);
      return;
    }
    auto it = texts.find(key);
    if(it == texts.end()) {
      ADD_FAILURE() << "No golden text for `" << key << "` in " << path << " (generate it with LALA_UPDATE_GOLDEN=1).";
      return;
    }
    EXPECT_EQ(trim(text), it->second) << "Golden text of `" << key << "` in " << path << ".";
  }

  ~Golden() {
    if(update) {
      std::filesystem::create_directories(path.parent_path());
      std::ofstream out(path);
      for(const auto& [key, text] : texts) {
        out << "=== " << key << '\n' << text << '\n';
      }
    }
  }
};

} // namespace golden

#endif
