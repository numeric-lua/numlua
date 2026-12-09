--
-- frombuffer for byte-sized dtypes.
--

local numlua = require("numlua")

test("frombuffer reads uint8 bytes", function()
  assert_tensor(numlua.frombuffer("\1\2\255", "uint8"), { 1, 2, 255 })
end)

test("frombuffer decodes signed int8", function()
  assert_tensor(numlua.frombuffer("\255\128\127", "int8"),
    { -1, -128, 127 })
end)

test("frombuffer decodes bool", function()
  assert_tensor(numlua.frombuffer("\0\1\2", "bool"),
    { false, true, true })
end)

test("frombuffer honors offset and count", function()
  assert_tensor(numlua.frombuffer("\9\1\2\3", "uint8", 2, 1), { 1, 2 })
end)

test("frombuffer validates inputs", function()
  assert_error(function() numlua.frombuffer(1) end, "string")
  assert_error(function() numlua.frombuffer("\1", "complex64") end, "supported")
  assert_error(function() numlua.frombuffer("\1", "uint8", 2) end,
    "exceed")
  assert_error(function() numlua.frombuffer("\1", "uint8", nil, 2) end,
    "offset")
end)
