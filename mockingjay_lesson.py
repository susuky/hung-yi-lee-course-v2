from mockingjay_common import *
import mockingjay_part1,mockingjay_part2,mockingjay_part3
if __name__=='__main__':
 all_sections=[]
 for i,m in enumerate([mockingjay_part1,mockingjay_part2,mockingjay_part3],1):
  part=m.build();save(f'sources/notes/{P}-mockingjay-body-part{i}.json',part);all_sections+=part
 save(f'sources/notes/{P}-mockingjay-body.json',all_sections)
 print(len(all_sections),'body sections',sum(x['html'].count('<figure>') for x in all_sections),'figures')
