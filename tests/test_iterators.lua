--
-- nditer order/multi_index/reset and broadcast iterators.
--

local numlua = require("numlua")

test("nditer supports Fortran order", function()
  local iterator = numlua.nditer(numlua.array({ { 1, 2 }, { 3, 4 } },
    { dtype = "int64" }), { order = "F" })
  assert_eq(iterator(), 1)
  assert_eq(iterator(), 3)
  assert_eq(iterator(), 2)
  assert_eq(iterator(), 4)
  assert_eq(iterator(), nil)
end)

test("nditer returns multi-index coordinates", function()
  local iterator = numlua.nditer(numlua.array({ { 1, 2 }, { 3, 4 } },
    { dtype = "int64" }), { multi_index = true })
  local value, index = iterator()
  assert_eq(value, 1)
  assert_eq(table.concat(index, "x"), "1x1")
  value, index = iterator()
  assert_eq(value, 2)
  assert_eq(table.concat(index, "x"), "1x2")
end)

test("nditer exposes a reset function", function()
  local iterator, reset = numlua.nditer(numlua.array({ 5, 6 }))
  assert_eq(iterator(), 5)
  reset()
  assert_eq(iterator(), 5)
  assert_error(function() numlua.nditer(numlua.zeros(1),
    { order = "A" }) end, "order")
end)

test("broadcast iterator yields broadcast values", function()
  local info = numlua.broadcast(numlua.zeros(2, 1), numlua.ones(3))
  local first = info.iter()
  assert_eq(#first, 2)
  assert_eq(first[1], 0)
  assert_eq(first[2], 1)
  info.reset()
  local count = 0
  while info.iter() ~= nil do count = count + 1 end
  assert_eq(count, 6)
end)

test("broadcast metadata and reset coexist", function()
  local info = numlua.broadcast(numlua.zeros(2, 1), numlua.ones(3))
  assert_eq(info.ndim, 2)
  assert_eq(info.numiter, 6)
  assert_eq(table.concat(info.shape, "x"), "2x3")
  info.iter()
  info.reset()
  assert_eq(info.iter()[1], 0)
end)
