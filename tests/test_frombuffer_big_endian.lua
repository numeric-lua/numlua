--
-- Big-endian frombuffer aliases.
--

local numlua = require("numlua")

test("frombuffer decodes >i2", function()
  assert_tensor(numlua.frombuffer("\0\1\255\255", ">i2"), { 1, -1 })
end)

test("frombuffer decodes >i4", function()
  assert_tensor(numlua.frombuffer("\0\0\0\1\255\255\255\255", ">i4"),
    { 1, -1 })
end)

test("frombuffer decodes >f4", function()
  assert_near(numlua.frombuffer("\63\128\0\0", ">f4"):get(1), 1, 1e-7)
end)

test("frombuffer decodes >f8", function()
  assert_near(numlua.frombuffer(
    "\63\240\0\0\0\0\0\0", ">f8"):get(1), 1, 0)
end)

test("frombuffer supports mixed endian aliases", function()
  assert_tensor(numlua.frombuffer("\1\0", "<i2"), { 1 })
  assert_tensor(numlua.frombuffer("\0\1", ">i2"), { 1 })
end)
