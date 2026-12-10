--
-- frombuffer dtype defaults and aliases.
--

local numlua = require("numlua")

test("frombuffer defaults to float64", function()
  local value = numlua.frombuffer("\0\0\0\0\0\0\240\63")
  assert_eq(value:dtype(), "float64")
  assert_near(value:get(1), 1, 0)
end)

test("frombuffer accepts |u1", function()
  assert_tensor(numlua.frombuffer("\1\255", "|u1"), { 1, 255 })
end)

test("frombuffer accepts <i2", function()
  assert_tensor(numlua.frombuffer("\255\255", "<i2"), { -1 })
end)

test("frombuffer accepts <f4 and <f8", function()
  assert_near(numlua.frombuffer("\0\0\128\63", "<f4"):get(1), 1, 1e-7)
  assert_near(numlua.frombuffer(
    "\0\0\0\0\0\0\240\63", "<f8"):get(1), 1, 0)
end)

test("frombuffer validates aliases", function()
  assert_error(function() numlua.frombuffer("\1", "<i8") end, "supported")
  assert_error(function() numlua.frombuffer("\1", "|u1", 2) end, "exceed")
end)
