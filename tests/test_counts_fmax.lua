--
-- count=-1 for frombuffer/fromiter/unpackbits and NaN-ignoring fmax/fmin.
--

local numlua = require("numlua")

test("frombuffer count=-1 reads all elements", function()
  assert_tensor(numlua.frombuffer("\1\0\0\0\2\0\0\0", "int32", -1),
    { 1, 2 })
end)

test("fromiter count=-1 consumes the iterator", function()
  local i = 0
  local result = numlua.fromiter(function()
    i = i + 1
    if i <= 3 then return i end
  end, "int32", -1)
  assert_tensor(result, { 1, 2, 3 })
end)

test("unpackbits count=-1 returns all bits", function()
  assert_tensor(numlua.unpackbits({ 160 }, -1),
    { 1, 0, 1, 0, 0, 0, 0, 0 })
end)

test("fmax ignores NaNs", function()
  local result = numlua.fmax({ 1, 0 / 0 }, { 2, 3 })
  assert_eq(result:get(1), 2)
  assert_eq(result:get(2), 3)
end)

test("fmin ignores NaNs and preserves ints", function()
  local result = numlua.fmin({ 0 / 0, 4 }, { 2, 3 })
  assert_eq(result:get(1), 2)
  assert_eq(result:get(2), 3)
  assert_eq(numlua.dtype(result), numlua.dtype({ 1, 2 }))
end)
