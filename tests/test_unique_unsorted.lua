--
-- unique sorted=false and wrappers.
--

local numlua = require("numlua")

test("unique sorted=false preserves first-occurrence order", function()
  assert_tensor(numlua.unique({ 3, 1, 3, 2 }, { sorted = false }),
    { 3, 1, 2 })
  assert_tensor(numlua.unique({ 3, 1, 3 }, { sorted = false }),
    { 3, 1 })
end)

test("unique sorted=false supports axis", function()
  local result = numlua.unique(
    { { 2, 1 }, { 1, 2 }, { 2, 1 } },
    { axis = 1, sorted = false })
  assert_tensor(result, { { 2, 1 }, { 1, 2 } })
end)

test("unique_values sorted=false", function()
  assert_tensor(numlua.unique_values({ 3, 1, 3, 2 }, nil, nil, false),
    { 3, 1, 2 })
end)

test("unique_counts sorted=false", function()
  local values, counts = numlua.unique_counts({ 3, 1, 3 }, nil, nil, false)
  assert_tensor(values, { 3, 1 })
  assert_tensor(counts, { 2, 1 })
end)

test("unique_inverse/all sorted=false", function()
  local values, inverse = numlua.unique_inverse({ 3, 1, 3 }, nil, nil, false)
  assert_tensor(values, { 3, 1 })
  assert_tensor(inverse, { 1, 2, 1 })
  local all_values, index, inv, counts =
    numlua.unique_all({ 3, 1, 3 }, nil, nil, false)
  assert_tensor(all_values, { 3, 1 })
  assert_tensor(index, { 1, 2 })
  assert_tensor(inv, { 1, 2, 1 })
  assert_tensor(counts, { 2, 1 })
end)
