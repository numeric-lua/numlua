--
-- Floating-point frombuffer decoding.
--

local numlua = require("numlua")

test("frombuffer decodes float32", function()
  assert_tensor(numlua.frombuffer("\0\0\128\63", "float32"), { 1 }, 1e-7)
end)

test("frombuffer decodes negative float32", function()
  assert_tensor(numlua.frombuffer("\0\0\32\192", "float32"), { -2.5 })
end)

test("frombuffer decodes float64", function()
  assert_tensor(numlua.frombuffer(
    "\0\0\0\0\0\0\240\63", "float64"), { 1 })
end)

test("frombuffer decodes negative float64", function()
  assert_tensor(numlua.frombuffer(
    "\0\0\0\0\0\0\4\192", "float64"), { -2.5 })
end)

test("frombuffer decodes float infinity and validates dtype", function()
  local value = numlua.frombuffer("\0\0\128\127", "float32")
  assert_true(value:get(1) == math.huge)
  assert_error(function() numlua.frombuffer("\0", "complex256") end,
    "supported")
end)
