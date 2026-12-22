#include "NPU/NPUDialect.h"
#include "NPU/NPUOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"

using namespace mlir;

namespace {

struct AssignEventsPass
    : public PassWrapper<AssignEventsPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(AssignEventsPass)

  AssignEventsPass() = default;
  AssignEventsPass(const AssignEventsPass &other) : PassWrapper(other) {}

  Option<int64_t> numEvents{
      *this, "num-events",
      llvm::cl::desc("Number of physical hardware event flags / semaphores"),
      llvm::cl::init(8)};

  StringRef getArgument() const final { return "npu-assign-events"; }
  StringRef getDescription() const final {
    return "Assign physical hardware event_id attributes to !npu.token ops";
  }

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    MLIRContext *ctx = &getContext();
    auto i64Type = IntegerType::get(ctx, 64);

    // Map each SSA !npu.token value to its assigned physical event_id.
    llvm::DenseMap<Value, int64_t> tokenToEventId;
    int64_t nextEventId = 0;

    auto allocateId = [&](Value token) -> int64_t {
      auto it = tokenToEventId.find(token);
      if (it != tokenToEventId.end())
        return it->second;
      int64_t id = nextEventId;
      nextEventId = (nextEventId + 1) % std::max<int64_t>(1, numEvents);
      tokenToEventId[token] = id;
      return id;
    };

    func.walk([&](Operation *op) {
      // Producers: event_signal and async DMA ops returning !npu.token
      if (auto sigOp = dyn_cast<npu::EventSignalOp>(op)) {
        int64_t id = allocateId(sigOp.getToken());
        sigOp.setEventIdAttr(IntegerAttr::get(i64Type, id));
        return;
      }
      if (auto dmaLoad = dyn_cast<npu::DMALoadOp>(op)) {
        int64_t id = allocateId(dmaLoad.getToken());
        dmaLoad->setAttr("event_id", IntegerAttr::get(i64Type, id));
        return;
      }
      if (auto dmaLoad2D = dyn_cast<npu::DMALoad2DOp>(op)) {
        int64_t id = allocateId(dmaLoad2D.getToken());
        dmaLoad2D->setAttr("event_id", IntegerAttr::get(i64Type, id));
        return;
      }
      if (auto dmaStore2D = dyn_cast<npu::DMAStore2DOp>(op)) {
        int64_t id = allocateId(dmaStore2D.getToken());
        dmaStore2D->setAttr("event_id", IntegerAttr::get(i64Type, id));
        return;
      }

      // Consumers: propagate the producer's event_id to event_wait / dma_wait
      if (auto waitOp = dyn_cast<npu::EventWaitOp>(op)) {
        auto it = tokenToEventId.find(waitOp.getToken());
        if (it != tokenToEventId.end())
          waitOp.setEventIdAttr(IntegerAttr::get(i64Type, it->second));
        return;
      }
      if (auto dmaWait = dyn_cast<npu::DMAWaitOp>(op)) {
        auto it = tokenToEventId.find(dmaWait.getToken());
        if (it != tokenToEventId.end())
          dmaWait->setAttr("event_id", IntegerAttr::get(i64Type, it->second));
        return;
      }
    });
  }
};

} // namespace

namespace mlir::npu {
std::unique_ptr<Pass> createAssignEventsPass() {
  return std::make_unique<AssignEventsPass>();
}
void registerAssignEventsPass() { PassRegistration<AssignEventsPass>(); }
} // namespace mlir::npu
