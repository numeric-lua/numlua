--
-- tobytes C/F order.
--

local numlua = require("numlua")

test("tobytes defaults to C order", function()
  local values = numlua.array({ { 1, 2 }, { 3, 4 } },
    { dtype = "uint8" })
  assert_eq(numlua.tobytes(values), "\1\2\3\4")
end)

test("tobytes supports F order for matrices", function()
  local values = numlua.array({ { 1, 2 }, { 3, 4 } },
    { dtype = "uint8" })
  assert_eq(numlua.tobytes(values, "F"), "\1\3\2\4")
end)

test("tobytes supports F order for 3-D tensors", function()
  local values = numlua.arange(1, 9, { dtype = "uint8" }):reshape(2, 2, 2)
  assert_eq(numlua.tobytes(values, "F"), "\1\5\3\7\2\6\4\8")
end)

test("tobytes F order matches a transposed flatten", function()
  local values = numlua.array({ { 1, 2, 3 }, { 4, 5, 6 } },
    { dtype = "int16" })
  local transposed = values:permute({ 2, 1 }):reshape(-1)
  assert_eq(numlua.tobytes(values, "F"),
    numlua.tobytes(numlua.array(transposed:totable(), { dtype = "int16" })))
end)

test("tobytes validates order", function()
  assert_error(function()
    numlua.tobytes(numlua.zeros(2), "X")
  end, "order")
end)
