--
-- Batched pinv, lstsq, and matrix_norm.
--

local numlua = require("numlua")

local function batch()
  return numlua.array({
    { { 2, 0 }, { 0, 4 } },
    { { 3, 0 }, { 0, 5 } },
  }, { dtype = "float64" })
end

test("batched pinv inverts matrix stacks", function()
  local a = batch()
  assert_tensor(numlua.linalg.pinv(a), {
    { { 0.5, 0 }, { 0, 0.25 } },
    { { 1 / 3, 0 }, { 0, 0.2 } },
  }, 1e-6)
  assert_error(function() numlua.linalg.pinv(numlua.zeros(2)) end,
    "matrix")
  assert_error(function() numlua.linalg.pinv(a, -1) end, "rcond")
end)

test("batched lstsq solves vector and matrix right-hand sides", function()
  local a = batch()
  local vector = numlua.array({ { 2, 8 }, { 3, 10 } },
    { dtype = "float64" })
  assert_tensor(numlua.linalg.lstsq(a, vector),
    { { 1, 2 }, { 1, 2 } }, 1e-6)
  local matrix = numlua.array({
    { { 2, 4 }, { 8, 16 } },
    { { 3, 6 }, { 10, 20 } },
  }, { dtype = "float64" })
  assert_tensor(numlua.linalg.lstsq(a, matrix), {
    { { 1, 2 }, { 2, 4 } },
    { { 1, 2 }, { 2, 4 } },
  }, 1e-6)
end)

test("batched matrix_norm computes per-matrix norms", function()
  local a = batch()
  assert_tensor(numlua.linalg.matrix_norm(a), {
    math.sqrt(20), math.sqrt(34),
  }, 1e-6)
  assert_tensor(numlua.linalg.matrix_norm(a, 1), { 4, 5 }, 1e-6)
  assert_tensor(numlua.linalg.matrix_norm(a, math.huge), { 4, 5 }, 1e-6)
  assert_tensor(numlua.linalg.matrix_norm(a, 2), { 4, 5 }, 1e-6)
  assert_error(function() numlua.linalg.matrix_norm(numlua.zeros(2)) end,
    "matrix")
end)
