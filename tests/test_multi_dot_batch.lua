--
-- Batched multi_dot.
--

local numlua = require("numlua")

test("multi_dot processes batches", function()
  local a = numlua.array({
    { { 1, 2 }, { 3, 4 } }, { { 2, 0 }, { 0, 2 } },
  }, { dtype = "float64" })
  local b = numlua.array({
    { { 5, 6 }, { 7, 8 } }, { { 1, 2 }, { 3, 4 } },
  }, { dtype = "float64" })
  local result = numlua.linalg.multi_dot({ a, b })
  assert_shape(result, { 2, 2, 2 })
  assert_tensor(result, {
    a:select(1, 1):matmul(b:select(1, 1)):totable(),
    a:select(1, 2):matmul(b:select(1, 2)):totable(),
  }, 1e-6)
  assert_error(function()
    numlua.linalg.multi_dot({ a, b:narrow(1, 1, 1) })
  end, "batch")
end)
