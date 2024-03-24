import os
import shutil
import argparse


# obtain labels dict
def read_yaml(yaml_path):
    with open(yaml_path, 'r') as f:
        data = f.readlines()

    # create license plate labels as a dictionary
    # ie. {'A': 0, 'B': 1, 'C': 2, ...}  
    labels = {}

    for item in data:
        if item.startswith('names:'):
            names = item.lstrip('names: [').rstrip(']\n')
            names = names.split(',')
            for count, name in enumerate(names):
                name = name.replace("'", "").strip()
                labels[name] = count

            return labels

def main():
    # parse argument
    parser = argparse.ArgumentParser()
    parser.add_argument('-i', '--input_dir', type=str, help='input directory', required=True)
    opt = parser.parse_args()

    # define input directory
    input_dir = opt.input_dir
    output_filename = 'multi_' + input_dir.strip('/').split('/')[-1]
    output_dir = '/' + '/'.join(input_dir.strip('/').split('/')[:-1]) + f'/{output_filename}/'

    # obtain the name and classes for each head
    head_classes = {}
    with open('heads.txt', 'r') as f:
        data = f.readlines()
        for idx, item in enumerate(data):
            if idx == 0:
                heads = item.strip().replace(' ','').split(',')
            else:
                head_labels = item.strip().replace(' ','').split(',')
                head_classes[heads[idx-1]] = head_labels

    # obtain new labels for multi-dataset
    new_labels = []
    for item in list(head_classes.values()):
        new_labels += item

    # create dictionary for class remapping
    labels = read_yaml(opt.input_dir+'data.yaml')

    word2num = {'zero': '0', 'one': '1', 'two': '2', 'three': '3', 'four': '4',
                'five': '5', 'six': '6', 'seven': '7', 'eight': '8', 'nine': '9'}
    remapping = {}
    for count, key in enumerate(labels.keys()):
        if key in list(word2num.keys()):
            num = word2num[key]
            remapping[count] = new_labels.index(num)
        else:
            remapping[count] = new_labels.index(key)
    
    # create multi-dataset folder
    files = [file for file in os.listdir(input_dir) if '.' not in file]
    if not os.path.exists(output_dir):
        os.mkdir(output_dir)

        for head in list(head_classes.keys()):
            os.mkdir(output_dir+head+'/')
            os.mkdir(output_dir+head+'/labels/')
            for item in files:
                os.mkdir(output_dir+head+'/labels/'+item+'/')

        os.mkdir(output_dir+'images/')
        for item in files:
            os.mkdir(output_dir+'images/'+item+'/')

    # separate labels into multi-dataset
    for item in files:
        labels_path = input_dir + item + '/labels'
        labels = os.listdir(labels_path)

        for label in labels:
            label_path = input_dir + item + '/labels/' + label
            
            multi_labels = [[] for _ in head_classes]
            with open(label_path, 'r') as f:
                data = f.readlines()
                for row in data:
                    cls = int(row.strip().split(' ')[0])
                    new_cls = remapping[cls]

                    for i in range(len(head_classes)):
                        range_val = sum([len(list(head_classes.values())[j]) for j in range(i+1)])
                        if new_cls < range_val:
                            multi_labels[i].append(str(new_cls) + row[len(str(cls)):])
                            break

            # recreate labels
            for idx, head in enumerate(list(head_classes.keys())):
                path = output_dir + head + '/labels/' + item + '/'
                with open(path+label, 'w') as f:
                    for multi_label in multi_labels[idx]:
                        f.write(multi_label)

            # copy image
            image = '.'.join(label.split('.')[:-1]) + '.jpg'
            source = input_dir + item + '/images/' + image
            dest = output_dir + 'images/' + item + '/' + image
            shutil.copy(source, dest)

        #     break
        # break

    # create data.yaml
    with open(output_dir+'data.yaml', 'w') as f:
        f.write(f'nc: {len(new_labels)}\n')
        f.write('names: [')
        keys = [f"'{item}'" for item in new_labels]
        f.write(f"{', '.join(keys)}")
        f.write(']')

if __name__ == "__main__":
    main()
