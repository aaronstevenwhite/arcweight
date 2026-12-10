#include <fst/fstlib.h>
#include <fst/script/fst-class.h>
#include <fst/script/fstscript.h>
#include <fst/script/weight-class.h>

namespace fst {
using Tropical64Weight = TropicalWeightTpl<double>;
using Tropical64Arc = ArcTpl<Tropical64Weight>;
REGISTER_FST(VectorFst, Tropical64Arc);
REGISTER_FST(ConstFst, Tropical64Arc);
namespace script {
REGISTER_FST_CLASSES(Tropical64Arc);
REGISTER_FST_OPERATIONS(Tropical64Arc);
REGISTER_FST_WEIGHT(Tropical64Weight);
}  // namespace script
}  // namespace fst
