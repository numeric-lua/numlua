--
-- Array-like inputs for bincount/histogram/partition.
--

local numlua = require("numlua")

test("bincount accepts a table", function()
  assert_tensor(numlua.bincount({ 1, 1, 2 }), { 0, 2, 1 })
end)

test("histogram accepts a table", function()
  local counts, edges = numlua.histogram({ 1, 2, 3 }, { bins = 2 })
  assert_shape(counts, { 2 })
  assert_shape(edges, { 3 })
end)

test("histogram2d accepts tables", function()
  local counts = numlua.histogram2d({ 1, 2 }, { 1, 2 },
    { bins = 2 })
  assert_shape(counts, { 2, 2 })
end)

test("partition accepts a table", function()
  assert_tensor(numlua.partition({ 3, 1, 2 }, 1), { 1, 2, 3 })
end)

test("argpartition accepts a table", function()
  assert_tensor(numlua.argpartition({ 3, 1, 2 }, 1), { 2, 3, 1 })
end)
