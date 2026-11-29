--
-- place, fill_diagonal, and mask-aware copyto.
--

local numlua = require("numlua")

test("place fills selected positions with cyclic values", function()
  local values = numlua.array({ 1, 2, 3, 4 })
  local result = numlua.place(values, numlua.array({ true, false, true, true }),
    { 9, 8 })
  assert_true(result == values)
  assert_tensor(values, { 9, 2, 8, 9 })
  assert_error(function() numlua.place(values, numlua.array({
    true, false, true, true, true,
  }), 0) end, "mask has")
end)

test("fill_diagonal writes the main diagonal", function()
  local values = numlua.zeros(2, 3)
  assert_true(numlua.fill_diagonal(values, 7) == values)
  assert_tensor(values, { { 7, 0, 0 }, { 0, 7, 0 } })
  assert_error(function() numlua.fill_diagonal(numlua.zeros(3), 1) end,
    "2-D")
  assert_error(function() numlua.fill_diagonal(numlua.zeros(2, 2), { 1 })
    end, "number or boolean")
end)

test("copyto supports a where mask", function()
  local destination = numlua.array({ 1, 2, 3 })
  numlua.copyto(destination, numlua.array({ 9, 9, 9 }),
    numlua.array({ true, false, true }))
  assert_tensor(destination, { 9, 2, 9 })
end)
