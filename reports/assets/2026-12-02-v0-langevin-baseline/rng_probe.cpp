// Draw from the production shared library without creating atoms or running dynamics.
#include "lammps.h"
#include "library.h"
#include "random_mars.h"
#include <cstdio>
#include <vector>

int main(int argc, char **argv) {
  auto *lmp = static_cast<LAMMPS_NS::LAMMPS *>(lammps_open_no_mpi(argc, argv, nullptr));
  const int bases[] = {913731, 923731, 933731, 310913731, 410923731, 510933731,
                       154680121, 487310567, 762945379};
  std::vector<double> draws(65536);
  FILE *out = std::fopen("draws.bin", "wb");
  if (!out) return 2;
  for (int base : bases) {
    for (int rank = 0; rank < 8; ++rank) {
      LAMMPS_NS::RanMars stream(lmp, base + rank);
      for (double &draw : draws) draw = stream.gaussian();
      if (std::fwrite(draws.data(), sizeof(double), draws.size(), out) != draws.size()) return 3;
    }
  }
  if (std::fclose(out)) return 4;
  lammps_close(lmp);
  lammps_mpi_finalize();
}
