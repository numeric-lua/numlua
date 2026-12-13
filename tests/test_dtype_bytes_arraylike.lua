--
-- Array-like inputs for dtype/byte/math helpers.
--

local numlua = require("numlua")

test("astype accepts a table", function()
  local result = numlua.astype({ 1, 2 }, "float64")
  assert_dtype(result, "float64")
  assert_tensor(result, { 1, 2 })
end)

test("dtype accepts a table", function()
  assert_eq(numlua.dtype({ 1, 2 }), numlua.dtype(numlua.array({ 1, 2 })))
end)

test("tobytes accepts a table", function()
  local bytes = numlua.tobytes({ 1, 2 })
  assert_eq(#bytes, #numlua.tobytes(numlua.array({ 1, 2 })))
end)

test("sinc accepts a table", function()
  assert_near(numlua.sinc({ 0, 1 }):totable(), { 1, 0 }, 1e-6)
end)

test("isnan accepts a table", function()
  assert_tensor(numlua.isnan({ 0 / 0, 1 }), { true, false })
end)
