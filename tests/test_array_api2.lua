--
-- vecdot/unstack/sliding_window_view/broadcast/nditer.
--

local numlua = require("numlua")

test("vecdot reduces the selected axis", function()
  assert_near(numlua.vecdot(numlua.array({ 1, 2, 3 }),
    numlua.array({ 4, 5, 6 })):item(), 32, 1e-6)
  local batched = numlua.vecdot(numlua.array({ { 1, 2 }, { 3, 4 } }),
    numlua.array({ { 5, 6 }, { 7, 8 } }), 2)
  assert_tensor(batched, { 17, 53 })
end)

test("unstack returns slices without the selected axis", function()
  local matrix = numlua.array({ { 1, 2, 3 }, { 4, 5, 6 } },
    { dtype = "int64" })
  local rows = numlua.unstack(matrix, 1)
  assert_eq(#rows, 2)
  assert_tensor(rows[1], { 1, 2, 3 })
  assert_tensor(rows[2], { 4, 5, 6 })
  local columns = numlua.unstack(matrix, 2)
  assert_eq(#columns, 3)
  assert_tensor(columns[1], { 1, 4 })
  assert_tensor(columns[3], { 3, 6 })
end)

test("sliding_window_view builds 1-D windows", function()
  local windows = numlua.sliding_window_view(
    numlua.array({ 1, 2, 3, 4, 5 }, { dtype = "int64" }), 3)
  assert_shape(windows, { 3, 3 })
  assert_tensor(windows, { { 1, 2, 3 }, { 2, 3, 4 }, { 3, 4, 5 } })
  assert_error(function()
    numlua.sliding_window_view(numlua.zeros(3), 4)
  end, "exceeds")
end)

test("broadcast reports the common shape", function()
  local info = numlua.broadcast(numlua.zeros(2, 1), numlua.zeros(3))
  assert_eq(info.ndim, 2)
  assert_eq(info.numiter, 6)
  assert_eq(table.concat(info.shape, "x"), "2x3")
  assert_error(function() numlua.broadcast() end, "at least one")
end)

test("nditer yields flat values in order", function()
  local iterator = numlua.nditer(numlua.array({ { 1, 2 }, { 3, 4 } },
    { dtype = "int64" }))
  assert_eq(iterator(), 1)
  assert_eq(iterator(), 2)
  assert_eq(iterator(), 3)
  assert_eq(iterator(), 4)
  assert_eq(iterator(), nil)
end)
