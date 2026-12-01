-- Word layout for the private illustrated Markdown manuscript.
-- Start each figure on a new page and keep its full aspect ratio.
function Header(heading)
  if heading.level == 2 and pandoc.utils.stringify(heading):match("^Figure %d+%.") then
    local title = pandoc.utils.stringify(heading.content)
    title = title:gsub("&", "&amp;"):gsub("<", "&lt;"):gsub(">", "&gt;")
    return pandoc.RawBlock("openxml",
      '<w:p><w:pPr><w:pStyle w:val="Heading2"/><w:pageBreakBefore/></w:pPr>' ..
      '<w:r><w:t>' .. title .. '</w:t></w:r></w:p>')
  end
end

function Image(image)
  if image.src:match("Figure1_overview%.png$") then
    image.attributes.width = "4.95in"
  elseif image.src:match("Figure6_subtype_gallery%.png$") then
    image.attributes.width = "6.4in"
  elseif image.src:match("Figure8_programs_vs_labels%.png$") then
    image.attributes.width = "5.35in"
  else
    image.attributes.width = "5.65in"
  end
  return image
end
