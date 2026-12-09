--
-- Multi-byte frombuffer dtypes.
--

local numlua = require("numlua")

test("frombuffer reads little-endian int16", function()
  assert_tensor(numlua.frombuffer("\1\0\2\0", "int16"), { 1, 2 })
end)

test("frombuffer decodes negative int16", function()
  assert_tensor(numlua.frombuffer("\255\255", "int16"), { -1 })
end)

test("frombuffer reads little-endian int32", function()
  assert_tensor(numlua.frombuffer("\1\0\0\0\2\0\0\0", "int32"), { 1, 2 })
end)

test("frombuffer decodes int32 offset/count", function()
  assert_tensor(numlua.frombuffer("\0\0\0\0\255\255\255\255", "int32", 1, 4),
    { -1 })
end)

test("frombuffer validates multi-byte bounds", function()
  assert_error(function() numlua.frombuffer("\1\0\0", "int16", 2) end,
    "exceed")
  assert_error(function() numlua.frombuffer("\1\0", "float32") end,
    "supported")
end)
