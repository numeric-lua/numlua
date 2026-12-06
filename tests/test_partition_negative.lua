--
-- Negative kth indices for partition/argpartition.
--

local numlua = require("numlua")

local values = numlua.array({ 3, 1, 2 }, { dtype = "int64" })

test("partition accepts kth=-1", function()
  assert_tensor(numlua.partition(values, -1), { 1, 2, 3 })
  assert_eq(numlua.partition(values, -1):get(3), 3)
end)

test("argpartition accepts kth=-1", function()
  local indices = numlua.argpartition(values, -1)
  assert_eq(indices:get(3), 1)
end)

test("partition accepts a table of negative kth values", function()
  assert_tensor(numlua.partition(values, { -1, 1 }), { 1, 2, 3 })
end)

test("partition rejects zero and out-of-range kth", function()
  assert_error(function() numlua.partition(values, 0) end, "out of range")
  assert_error(function() numlua.partition(values, 4) end, "out of range")
  assert_error(function() numlua.partition(values, -4) end, "out of range")
end)

test("argpartition validates negative kth", function()
  assert_error(function() numlua.argpartition(values, -4) end, "out of range")
  assert_error(function() numlua.argpartition(values, 0) end, "out of range")
end)
