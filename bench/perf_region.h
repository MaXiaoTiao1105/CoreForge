// Optional perf-stat control region. Never used by correctness or timing modes.
#pragma once
#include <unistd.h>
#include <iostream>
#include <string>
#include <stdexcept>
#include <poll.h>
#include <cerrno>
#include <cstring>
#include <cstdlib>
static inline void perf_control(const char* command) {
  const char *ctl = std::getenv("CF_PERF_CTL"), *ack = std::getenv("CF_PERF_ACK");
  if (!ctl || !ack) throw std::runtime_error("perf control descriptors missing");
  const int out = std::stoi(ctl), in = std::stoi(ack);
  const size_t size = std::strlen(command);
  if (::write(out, command, size) != static_cast<ssize_t>(size))
    throw std::runtime_error("perf control write failed");
  std::string response;
  for (int bytes = 0; bytes < 16; ++bytes) {
    pollfd fd{in, POLLIN, 0};
    if (::poll(&fd, 1, 2000) <= 0) throw std::runtime_error("perf acknowledgement timeout");
    char ch;
    if (::read(in, &ch, 1) != 1) throw std::runtime_error("perf acknowledgement failed");
    if (ch == '\n' || ch == '\0') {
      if (response.empty()) continue;
      if (response == "ack") return;
      break;
    }
    response += ch;
  }
  throw std::runtime_error("invalid perf acknowledgement");
}
template<class Call> static void profile_region(Call call) {
  constexpr int iterations = 8;
  for (int i = 0; i < 3; ++i) call();
  perf_control("enable\n");
  for (int i = 0; i < iterations; ++i) call();
  perf_control("disable\n");
  std::cout << "PERF_REGION iterations=" << iterations << " warmups=3\n";
}
