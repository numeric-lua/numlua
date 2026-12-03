--
-- NumPy 2.0 unique_* helpers and concat alias.
--

local numlua = require("numlua")

test("unique_values returns sorted values", function()
  assert_tensor(numlua.unique_values(numlua.array({ 3, 1, 3 },
    { dtype = "int64" })), { 1, 3 })
end)

test("unique_counts returns values and counts", function()
  local values, counts = numlua.unique_counts(numlua.array({ 3, 1, 3 },
    { dtype = "int64" }))
  assert_tensor(values, { 1, 3 })
  assert_tensor(counts, { 1, 2 })
end)

test("unique_inverse maps back to unique values", function()
  local source = { 3, 1, 3 }
  local values, inverse = numlua.unique_inverse(numlua.array(source,
    { dtype = "int64" }))
  assert_shape(inverse, { 3 })
  for index = 1, #source do
    assert_eq(values:get(inverse:get(index)), source[index])
  end
end)

test("unique_all returns values/index/inverse/counts", function()
  local values, indices, inverse, counts = numlua.unique_all(
    numlua.array({ 3, 1, 3 }, { dtype = "int64" }))
  assert_tensor(values, { 1, 3 })
  assert_tensor(indices, { 2, 1 })
  assert_shape(inverse, { 3 })
  assert_tensor(counts, { 1, 2 })
end)

test("concat aliases concatenate with a 1-based axis", function()
  local a = numlua.array({ { 1, 2 }, { 3, 4 } }, { dtype = "int64" })
  assert_shape(numlua.concat({ a, a }), { 4, 2 })
  assert_shape(numlua.concat({ a, a }, 2), { 2, 4 })
end)
