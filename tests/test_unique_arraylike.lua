--
-- Array-like inputs for unique helpers.
--

local numlua = require("numlua")

test("unique accepts a table", function()
  assert_tensor(numlua.unique({ 3, 1, 3, 2 }), { 1, 2, 3 })
end)

test("unique_values accepts a table", function()
  assert_tensor(numlua.unique_values({ 3, 1, 3 }), { 1, 3 })
end)

test("unique_counts accepts a table", function()
  local values, counts = numlua.unique_counts({ 3, 1, 3 })
  assert_tensor(values, { 1, 3 })
  assert_tensor(counts, { 1, 2 })
end)

test("unique_inverse accepts a table", function()
  local values, inverse = numlua.unique_inverse({ 3, 1, 3 })
  assert_tensor(values, { 1, 3 })
  assert_tensor(inverse, { 2, 1, 2 })
end)

test("unique_all accepts a table", function()
  local values, indices, inverse, counts = numlua.unique_all({ 3, 1, 3 })
  assert_tensor(values, { 1, 3 })
  assert_tensor(indices, { 2, 1 })
  assert_tensor(inverse, { 2, 1, 2 })
  assert_tensor(counts, { 1, 2 })
end)
