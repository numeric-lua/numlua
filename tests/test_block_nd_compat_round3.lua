--
-- N-D block, implicit einsum output, bmat/asmatrix/disp/sctypes.
--

local numlua = require("numlua")

test("block assembles N-D tiles recursively", function()
  local a = numlua.array({
    { { 1, 2 }, { 3, 4 } },
    { { 5, 6 }, { 7, 8 } },
  }, { dtype = "float64" })
  local b = a:mul(10)
  local flat = numlua.block({ a, b })
  assert_shape(flat, { 2, 2, 4 })
  assert_near(flat:get(1, 1, 1), 1, 1e-9)
  assert_near(flat:get(1, 1, 3), 10, 1e-9)
  local nested = numlua.block({ { a, b }, { a, b } })
  assert_shape(nested, { 2, 4, 4 })
  assert_near(nested:get(2, 1, 1), 5, 1e-9)
  local deep = numlua.block({
    { { a, b }, { a, b } },
    { { a, b }, { a, b } },
  })
  assert_shape(deep, { 4, 4, 4 })
  assert_near(deep:get(3, 1, 1), 1, 1e-9)
  assert_error(function()
    numlua.block({ a, numlua.zeros(2, 2, 2, 2) })
  end, "same rank")
  assert_error(function()
    numlua.block({ { numlua.zeros(2, 2) }, { numlua.zeros(2) } })
  end, "2-D")
end)

test("einsum implicit output sorts surviving labels", function()
  local a = numlua.array({ { 1, 2 }, { 3, 4 } }, { dtype = "float64" })
  local b = numlua.array({ { 5, 6 }, { 7, 8 } }, { dtype = "float64" })
  assert_near(numlua.einsum("ij,jk", a, b):totable(), a:matmul(b):totable(),
    1e-9)
  assert_near(numlua.einsum("ji", a):totable(), a:t():totable(), 1e-9)
  assert_near(numlua.einsum("ii", a):item(), 5, 1e-9)
  local u = numlua.array({ 1, 2 }, { dtype = "float64" })
  local v = numlua.array({ 3, 4 }, { dtype = "float64" })
  assert_near(numlua.einsum("i,i", u, v):item(), 11, 1e-9)
  assert_near(numlua.einsum("ij,ij", a, b):item(), 70, 1e-9)
  local left = numlua.array({
    { { 1, 2 }, { 3, 4 } },
    { { 5, 6 }, { 7, 8 } },
  }, { dtype = "float64" })
  local right = numlua.array({
    { { 10, 20 }, { 30, 40 } },
  }, { dtype = "float64" })
  local implicit = numlua.einsum("...ij,...jk", left, right)
  local explicit = numlua.einsum("...ij,...jk->...ik", left, right)
  assert_near(implicit:totable(), explicit:totable(), 1e-9)
  local traces = numlua.einsum("...ii", left)
  assert_shape(traces, { 2 })
  assert_near(traces:totable(), { 5, 13 }, 1e-9)
end)

test("bmat stacks nested matrix blocks", function()
  local a = numlua.array({ { 1, 2 } }, { dtype = "float64" })
  local b = numlua.array({ { 3, 4 } }, { dtype = "float64" })
  local c = numlua.array({ { 5, 6 } }, { dtype = "float64" })
  local d = numlua.array({ { 7, 8 } }, { dtype = "float64" })
  local matrix = numlua.bmat({ { a, b }, { c, d } })
  assert_shape(matrix, { 2, 4 })
  assert_near(matrix:totable(), { { 1, 2, 3, 4 }, { 5, 6, 7, 8 } }, 1e-9)
  local row = numlua.bmat({ numlua.array({ 1, 2 }), numlua.array({ 3, 4 }) })
  assert_shape(row, { 1, 4 })
  assert_near(row:totable(), { { 1, 2, 3, 4 } }, 1e-9)
  local numeric = numlua.bmat({ { 1, 2 }, { 3, 4 } })
  assert_shape(numeric, { 2, 2 })
  assert_error(function() numlua.bmat({}) end, "non-empty")
end)

test("asmatrix/mat coerce inputs to 2-D views", function()
  local row = numlua.asmatrix(numlua.array({ 1, 2, 3 }))
  assert_shape(row, { 1, 3 })
  local column = numlua.asmatrix({ { 1 }, { 2 } }, "float64")
  assert_shape(column, { 2, 1 })
  assert_dtype(column, "float64")
  local scalar = numlua.mat(5)
  assert_shape(scalar, { 1, 1 })
  local matrix = numlua.array({ { 1, 2 }, { 3, 4 } })
  assert_shape(numlua.asmatrix(matrix), { 2, 2 })
  assert_error(function() numlua.asmatrix(numlua.zeros(2, 2, 2)) end,
    "at most 2-D")
end)

test("disp prints array2string output and sctypes groups dtypes", function()
  local original_print = print
  local captured
  print = function(...) captured = table.concat({ ... }, " ") end
  local ok, err = pcall(function()
    return numlua.disp(numlua.array({ 1, 2 }), 80, 4)
  end)
  print = original_print
  assert_true(ok, tostring(err))
  assert_true(type(captured) == "string" and #captured > 0)
  assert_true(captured:find("1", 1, true) ~= nil)
  assert_true(type(numlua.sctypes.int) == "table" and
    #numlua.sctypes.int >= 4)
  assert_eq(numlua.sctypes.float[2].name, "float32")
  assert_eq(numlua.sctypes.complex[2].name, "complex128")
  assert_eq(numlua.sctypes.others[1].name, "bool")
end)
