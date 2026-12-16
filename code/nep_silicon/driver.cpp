// Reference evaluator: per-atom NEP energies and descriptors from NEP_CPU.
// usage: driver model.txt input.txt output.txt descriptor_dim
// input: N, then 9 box numbers (ax bx cx ay by cy az bz cz), then N lines "type x y z"
// output: per atom: energy, then the descriptor vector
#include "nep.h"
#include <fstream>
#include <iostream>
#include <iomanip>
#include <vector>
#include <cstdlib>
int main(int argc, char** argv)
{
  NEP nep(argv[1]);
  std::ifstream in(argv[2]);
  int n; in >> n;
  std::vector<double> box(9);
  for (auto& b : box) in >> b;
  std::vector<int> type(n);
  std::vector<double> pos(3 * n);
  for (int i = 0; i < n; ++i) in >> type[i] >> pos[i] >> pos[i + n] >> pos[i + 2 * n];
  std::vector<double> pot(n), force(3 * n), vir(9 * n);
  nep.compute(type, box, pos, pot, force, vir);
  int dim = std::atoi(argv[4]);
  std::vector<double> desc(dim * n);
  nep.find_descriptor(type, box, pos, desc);
  std::ofstream out(argv[3]);
  out << std::setprecision(17);
  out << n << " " << dim << "\n";
  for (int i = 0; i < n; ++i) {
    out << pot[i];
    for (int d = 0; d < dim; ++d) out << " " << desc[d * n + i];
    out << "\n";
  }
  return 0;
}
